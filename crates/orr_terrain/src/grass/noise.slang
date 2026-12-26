// Noise over the ground plane: what decides which blades stand, where dead patches lie and how a
// clearing's outline wobbles, and the gusts that cross a field. All but the gusts are remapped to a
// uniform 0 to 1 distribution, so a threshold at `1 - share` covers `share` of the ground.
module noise;

import orr_shaders.abi;
import orr_shaders.random;

// The lattice cell about a point, the point's offset in it and its quintic weights.
struct Lattice
{
    int2 cell;
    float2 offset;
    float2 weight;
}

// The lattice about `p` turned by the rotation `rot` (cosine, sine): off the axes, so
// features do not line up with the tiles.
Lattice lattice(float2 p, float2 rot)
{
    float2 q = float2(rot.x * p.x - rot.y * p.y, rot.y * p.x + rot.x * p.y);
    float2 f = q - floor(q);
    Lattice l;
    l.cell = int2(floor(q));
    l.offset = f;
    l.weight = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    return l;
}

// Hashes of a cell's corners (x0z0, x1z0, x0z1, x1z1), `seed` offsetting x. The lattice repeats
// every `mask + 1` cells, a power of two.
uint4 corner_hashes(int2 cell, uint seed, uint mask = ~0u)
{
    uint x0 = (uint(cell.x) & mask) + seed;
    uint x1 = (uint(cell.x + 1) & mask) + seed;
    uint k0 = (uint(cell.y) & mask) * 0x9e3779b9u;
    uint k1 = (uint(cell.y + 1) & mask) * 0x9e3779b9u;
    return uint4(pcg(x0 ^ k0), pcg(x1 ^ k0), pcg(x0 ^ k1), pcg(x1 ^ k1));
}

float blend(float4 v, float2 weight)
{
    float2 z = lerp(v.xz, v.yw, weight.x);
    return lerp(z.x, z.y, weight.y);
}

// Three independent value noises in 0 to 1 off one lattice.
float3 value_noise3(float2 p, uint seed)
{
    Lattice l = lattice(p, float2(0.8, 0.6));
    uint4 h = corner_hashes(l.cell, seed);
    return float3(blend(float4(h & 1023u) / 1024.0, l.weight),
                  blend(float4((h >> 10) & 1023u) / 1024.0, l.weight),
                  blend(float4((h >> 20) & 1023u) / 1024.0, l.weight));
}

// Quintic gradient noise on the lattice turned by `rot`, zero mean. Each corner's gradient
// is +-(dir + spread r), r uniform in [-1, 1]^2: features stretch across `dir`, the more
// the smaller `spread`.
float oriented_noise(float2 p, float2 rot, uint seed, float2 dir, float spread, uint mask = ~0u)
{
    Lattice l = lattice(p, rot);
    uint4 h = corner_hashes(l.cell, seed, mask);
    float2 d = float2(rot.x * dir.x - rot.y * dir.y, rot.y * dir.x + rot.x * dir.y);
    float4 sign = select((h >> 31) != 0, float4(1.0), float4(-1.0));
    float4 rx = float4(h & 0xffffu) / 32768.0 - 1.0;
    float4 rz = float4((h >> 16) & 0x7fffu) / 16384.0 - 1.0;
    float2 f = l.offset;
    float4 v = sign * (d.x + spread * rx) * (f.x - float4(0.0, 1.0, 0.0, 1.0))
        + sign * (d.y + spread * rz) * (f.y - float4(0.0, 0.0, 1.0, 1.0));
    return blend(v, l.weight);
}

// The cells the gusts repeat after, a power of two: far more of them than a field is wide.
[Host]
public static const uint GUST_PERIOD = 256;

// The swell of a gust at `p`, in cells of its lattice: zero mean, about -1 to 1.
public float gust_noise(float2 p, uint seed)
{
    float n = oriented_noise(p, float2(1.0, 0.0), seed, float2(0.0), 1.0, GUST_PERIOD - 1);
    return clamp(2.5 * n, -1.0, 1.0);
}

// Quintic value noise, one lattice cell a unit of `p`. The odd polynomial is a least-squares
// fit of the raw noise's distribution.
public float uniform_noise(float2 p)
{
    Lattice l = lattice(p, float2(0.8, 0.6));
    uint4 h = corner_hashes(l.cell, 0);
    float n = blend(float4(h & 0xffffffu) / 16777216.0, l.weight) - 0.5;
    float n2 = n * n;
    return saturate(0.5 + n * (1.49767 + n2 * (-2.16135 + n2 * 0.73196)));
}

// Domain-warped, stretched fractal noise for patches, a feature about a unit of `p`. A slow
// value-noise triple shifts the domain and sets a stretch direction that turns across the
// ground; a near-isotropic octave gathers patches into clusters and three oriented octaves
// fray their outlines. The tanh of an odd polynomial fits the sum's distribution.
public float patch_noise(float2 p)
{
    float2 lp = 0.5 * p;
    float3 w = value_noise3(0.25 * lp, 0x51edu);
    float2 q = lp + 2.2 * (w.xy - 0.5);
    float angle = 6.28318531 * w.z;
    float2 dir = float2(cos(angle), sin(angle));
    float sum = 3.0 * oriented_noise(0.45 * q, float2(0.96, 0.28), 0x2b5fu, dir, 1.2)
        + 4.0 * oriented_noise(q, float2(0.8, 0.6), 0x9e37u, dir, 0.6)
        + 2.6 * oriented_noise(2.03 * q, float2(0.28, 0.96), 0x7f4au, dir, 0.6)
        + 1.7 * oriented_noise(4.1209 * q, float2(0.6, 0.8), 0x3c6fu, dir, 0.6);
    float n = sum / 11.3;
    float n2 = n * n;
    // The clamp keeps tanh finite where a driver builds it from exp; the sum stays inside it.
    return 0.5 + 0.5 * tanh(clamp(n * (5.96009 + n2 * (14.33164 - n2 * 0.70197)), -9.0, 9.0));
}
