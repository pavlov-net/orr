// Small fully connected networks in shaders: every layer but the last is followed by max(x, 0).
// `orr_lighting::nn` makes, fits and uploads them. Where the device has cooperative vectors a
// layer is one hardware multiply; elsewhere, Metal included, it is plain half math on vectors.
// Both take the same weights and give the same values up to rounding. Works in any shader stage,
// each thread on its own. Threads that run together are fastest on one shared network.
module nn;

import orr_shaders.abi;
import orr_shaders.coopvec;
import orr_shaders.features;

/// The most layers of weights a network has.
[Host] public static const uint NN_LAYERS = 8;

/// A network in memory.
public struct NetGpu
{
    uint64_t fast;       ///< the layers for cooperative vectors, null where the device has none
    half4* plain;        ///< the layers for plain math
    uint4 matrices[2];   ///< byte offsets of the layers' weights from `fast`
    uint4 biases[2];     ///< byte offsets of the layers' biases from `fast`
}

[ForceInline]
Vector<M> fast_layer<let M : int, let K : int>(Vector<K> v, NetGpu n, int l)
{
    return matmul_add<M, K>(v, n.fast, n.matrices[l >> 2][l & 3], Weights.F16, n.fast, n.biases[l >> 2][l & 3]);
}

// Per four outputs, one `half4` column for each input, then the bias. Returns the next layer.
[ForceInline]
half4* plain_layer<let M : int, let K : int>(half4 v[K], out half4 r[M], half4* m)
{
    [ForceUnroll]
    for (int i = 0; i < M; i++)
    {
        half4* row = m + i * (4 * K + 1);
        half4 s = row[4 * K];
        [ForceUnroll]
        for (int k = 0; k < K; k++)
        {
            s += row[4 * k] * v[k].x;
            s += row[4 * k + 1] * v[k].y;
            s += row[4 * k + 2] * v[k].z;
            s += row[4 * k + 3] * v[k].w;
        }
        r[i] = s;
    }
    return m + M * (4 * K + 1);
}

/// The outputs of network `net` at inputs `x`: `I` inputs, `L` hidden layers of `H` and `O`
/// outputs, the sizes it was made with. All but `L` are multiples of 4.
[ForceInline]
public void net_eval<let I : int, let H : int, let L : int, let O : int>(NetGpu* net, half x[I], out half y[O])
{
    NetGpu n = *net;
    if (COOPERATIVE_VECTORS)
    {
        Vector<I> u;
        [ForceUnroll]
        for (int k = 0; k < I; k++)
            u[k] = x[k];
        Vector<H> zero = Vector<H>(half(0.0));
        Vector<H> v = max(fast_layer<H, I>(u, n, 0), zero);
        [ForceUnroll]
        for (int l = 1; l < L; l++)
            v = max(fast_layer<H, H>(v, n, l), zero);
        Vector<O> o = fast_layer<O, H>(v, n, L);
        [ForceUnroll]
        for (int k = 0; k < O; k++)
            y[k] = o[k];
    }
    else
    {
        half4 u[I / 4];
        [ForceUnroll]
        for (int k = 0; k < I / 4; k++)
            u[k] = half4(x[4 * k], x[4 * k + 1], x[4 * k + 2], x[4 * k + 3]);
        half4 v[H / 4];
        half4 t[H / 4];
        half4* m = plain_layer<H / 4, I / 4>(u, t, n.plain);
        [ForceUnroll]
        for (int l = 1; l < L; l++)
        {
            [ForceUnroll]
            for (int k = 0; k < H / 4; k++)
                v[k] = max(t[k], half4(half(0.0)));
            m = plain_layer<H / 4, H / 4>(v, t, m);
        }
        [ForceUnroll]
        for (int k = 0; k < H / 4; k++)
            v[k] = max(t[k], half4(half(0.0)));
        half4 o[O / 4];
        plain_layer<O / 4, H / 4>(v, o, m);
        [ForceUnroll]
        for (int k = 0; k < O; k++)
            y[k] = o[k >> 2][k & 3];
    }
}
