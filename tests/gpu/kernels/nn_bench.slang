// Times small networks: per thread in a compute dispatch, per ray in a raygen shader, and training.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.pipeline;

static const uint TRACE = 1;
static const uint REORDER = 2;

// Byte offsets of each layer's matrix and bias from the start of a network, for the three copies.
struct Net
{
    uint4 cv_w[2];
    uint4 cv_b[2];
    uint4 f8_w[2];
    uint4 f8_b[2];
    uint4 soft_w[2];
    uint4 soft_b[2];
    uint4 train_w[2];
    uint4 train_b[2];
    uint at(uint4 v[2], int l)
    {
        return v[l >> 2][l & 3];
    }
}

struct Root
{
    float* out;
    Net* net;
    uint64_t cv;
    uint64_t soft;
    uint64_t f8;
    uint64_t train;
    uint64_t grad;
    float* master;
    float* moments;
    Tlas scene;
    uint width;
    uint height;
    // Of 256 threads, how many run the network.
    uint live;
    // How many different networks neighbouring threads pick from, and the bytes between them.
    uint nets;
    uint net_stride;
    uint soft_stride;
    uint f8_stride;
    uint mode;
    uint seed;
    uint step;
    float scale;
    uint count;
}
ORR_ROOT_INLINE(Root);

uint hash(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

float unit(uint h)
{
    return float(h >> 8) * (1.0 / 16777216.0);
}

half input_of(uint h, int i)
{
    return half(float((h * uint(2 * i + 1)) >> 12) * (2.0 / 1048576.0) - 1.0);
}

typealias CT = CoopVecComponentType;
typealias ML = CoopVecMatrixLayout;

[ForceInline]
CoopVec<half, M> layer<let M : int, let K : int>(CoopVec<half, K> v, uint64_t base, uint w, uint b, constexpr CT type, constexpr ML layout)
{
    return coopVecMatMulAdd<half, M, K>(v, type, (void*)(base + w), type, (void*)(base + b), CT::Float16, layout, false, 0);
}

[ForceInline]
CoopVec<half, N> relu<let N : int>(CoopVec<half, N> v)
{
    return max(v, CoopVec<half, N>(half(0)));
}

[ForceInline]
float3 eval_cv<let I : int, let H : int, let L : int, let O : int>(uint h, uint64_t base)
{
    CoopVec<half, I> x;
    [ForceUnroll]
    for (int i = 0; i < I; i++)
        x[i] = input_of(h, i);
    Net n = *root.net;
    CoopVec<half, H> v = relu(layer<H, I>(x, base, n.at(n.cv_w, 0), n.at(n.cv_b, 0), CT::Float16, ML::InferencingOptimal));
    [ForceUnroll]
    for (int l = 1; l < L; l++)
        v = relu(layer<H, H>(v, base, n.at(n.cv_w, l), n.at(n.cv_b, l), CT::Float16, ML::InferencingOptimal));
    let o = layer<O, H>(v, base, n.at(n.cv_w, L), n.at(n.cv_b, L), CT::Float16, ML::InferencingOptimal);
    return float3(o[0], o[1], o[2]);
}

[ForceInline]
float3 eval_f8<let I : int, let H : int, let L : int, let O : int>(uint h, uint64_t base)
{
    CoopVec<half, I> x;
    [ForceUnroll]
    for (int i = 0; i < I; i++)
        x[i] = input_of(h, i);
    Net n = *root.net;
    CoopVec<half, H> v = relu(layer<H, I>(x, base, n.at(n.f8_w, 0), n.at(n.f8_b, 0), CT::FloatE4M3, ML::InferencingOptimal));
    [ForceUnroll]
    for (int l = 1; l < L; l++)
        v = relu(layer<H, H>(v, base, n.at(n.f8_w, l), n.at(n.f8_b, l), CT::FloatE4M3, ML::InferencingOptimal));
    let o = layer<O, H>(v, base, n.at(n.f8_w, L), n.at(n.f8_b, L), CT::FloatE4M3, ML::InferencingOptimal);
    return float3(o[0], o[1], o[2]);
}

// Ordinary half maths. Weights are 4x4 blocks: for each block row of four outputs, one block of
// four half4 rows per four inputs. Sizes are multiples of 4.
[ForceInline]
void soft_layer<let M : int, let K : int>(half4 v[K], out half4 r[M], uint64_t base, uint w, uint b)
{
    half4* m = (half4*)(base + w);
    half4* bias = (half4*)(base + b);
    [ForceUnroll]
    for (int i = 0; i < M; i++)
    {
        half4 s = bias[i];
        [ForceUnroll]
        for (int k = 0; k < K; k++)
        {
            int at = (i * K + k) * 4;
            // Columns, so each is a multiply-add of a vector by a scalar.
            s += m[at] * v[k].x;
            s += m[at + 1] * v[k].y;
            s += m[at + 2] * v[k].z;
            s += m[at + 3] * v[k].w;
        }
        r[i] = s;
    }
}

[ForceInline]
float3 eval_soft<let I : int, let H : int, let L : int, let O : int>(uint h, uint64_t base)
{
    half4 x[I / 4];
    [ForceUnroll]
    for (int i = 0; i < I / 4; i++)
        x[i] = half4(input_of(h, 4 * i), input_of(h, 4 * i + 1), input_of(h, 4 * i + 2), input_of(h, 4 * i + 3));
    Net n = *root.net;
    half4 v[H / 4];
    half4 t[H / 4];
    soft_layer<H / 4, I / 4>(x, t, base, n.at(n.soft_w, 0), n.at(n.soft_b, 0));
    [ForceUnroll]
    for (int i = 0; i < H / 4; i++)
        v[i] = max(t[i], half4(0));
    [ForceUnroll]
    for (int l = 1; l < L; l++)
    {
        soft_layer<H / 4, H / 4>(v, t, base, n.at(n.soft_w, l), n.at(n.soft_b, l));
        [ForceUnroll]
        for (int i = 0; i < H / 4; i++)
            v[i] = max(t[i], half4(0));
    }
    half4 o[1];
    soft_layer<1, H / 4>(v, o, base, n.at(n.soft_w, L), n.at(n.soft_b, L));
    return float3(o[0].xyz);
}

[ForceInline]
float3 eval_null<let I : int>(uint h)
{
    half s = 0;
    [ForceUnroll]
    for (int i = 0; i < I; i++)
        s += input_of(h, i);
    return float3(s);
}

static const int NULL = 0;
static const int CV = 1;
static const int SOFT = 2;
static const int F8 = 3;

[ForceInline]
float3 eval<let KIND : int, let I : int, let H : int, let L : int, let O : int>(uint h)
{
    uint net = (h >> 9) % root.nets;
    if (KIND == CV)
        return eval_cv<I, H, L, O>(h, root.cv + net * root.net_stride);
    else if (KIND == F8)
        return eval_f8<I, H, L, O>(h, root.f8 + net * root.f8_stride);
    else if (KIND == SOFT)
        return eval_soft<I, H, L, O>(h, root.soft + net * root.soft_stride);
    else
        return eval_null<I>(h);
}

[ForceInline]
void body<let KIND : int, let I : int, let H : int, let L : int, let O : int>(uint2 p)
{
    if (any(p >= uint2(root.width, root.height)))
        return;
    uint i = p.y * root.width + p.x;
    uint h = hash(i ^ root.seed);
    float3 c = 0;
    if ((h & 255) < root.live)
        c = eval<KIND, I, H, L, O>(h);
    root.out[i] = c.x + c.y + c.z;
}

[ForceInline]
void rays<let KIND : int, let I : int, let H : int, let L : int, let O : int>()
{
    uint2 p = launch_index().xy;
    uint i = p.y * root.width + p.x;
    uint h = hash(i ^ root.seed);
    bool live = (h & 255) < root.live;
    float extra = 0;
    if ((root.mode & TRACE) != 0)
    {
        uint a = hash(h + 1), b = hash(h + 2), c = hash(h + 3), d = hash(h + 4), e = hash(h + 5);
        RayDesc ray;
        ray.Origin = float3(unit(a), unit(b), unit(c));
        float z = 2 * unit(d) - 1, phi = 6.2831853 * unit(e), r = sqrt(max(0, 1 - z * z));
        ray.Direction = float3(r * cos(phi), r * sin(phi), z);
        ray.TMin = 1e-4;
        ray.TMax = 10;
        Payload pay;
        pay.words = 0;
        Traced t = trace_hit(root.scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, pay);
        live = live && t.hit();
        if (t.hit())
        {
            extra = t.t();
            h = hash(h ^ t.primitive_index());
        }
        if ((root.mode & REORDER) != 0)
            t.reorder(live ? 1 : 0, 1);
    }
    float3 c = 0;
    if (live)
        c = eval<KIND, I, H, L, O>(h);
    root.out[i] = c.x + c.y + c.z + extra;
}

#define SHAPE(NAME, KIND, I, H, L, O)                                                                \
    [shader("compute")]                                                                             \
    [numthreads(8, 4, 1)]                                                                           \
    void c_##NAME(uint3 id: SV_DispatchThreadID)                                                    \
    {                                                                                               \
        body<KIND, I, H, L, O>(id.xy);                                                                 \
    }                                                                                               \
    [shader("raygeneration")]                                                                       \
    void r_##NAME()                                                                                 \
    {                                                                                               \
        rays<KIND, I, H, L, O>();                                                                      \
    }

SHAPE(null, NULL, 36, 64, 2, 4)
SHAPE(cv_16x2, CV, 16, 16, 2, 4)
SHAPE(cv_32x2, CV, 36, 32, 2, 4)
SHAPE(cv_64x2, CV, 36, 64, 2, 4)
SHAPE(cv_64x3, CV, 36, 64, 3, 4)
SHAPE(cv_64x4, CV, 48, 64, 4, 4)
SHAPE(cv_glass, CV, 32, 64, 3, 12)
SHAPE(cv_128x3, CV, 36, 128, 3, 4)
SHAPE(f8_64x2, F8, 36, 64, 2, 4)
SHAPE(f8_64x3, F8, 36, 64, 3, 4)
SHAPE(f8_64x4, F8, 48, 64, 4, 4)
SHAPE(f8_glass, F8, 32, 64, 3, 12)
SHAPE(f8_128x3, F8, 36, 128, 3, 4)
SHAPE(soft_16x2, SOFT, 16, 16, 2, 4)
SHAPE(soft_32x2, SOFT, 36, 32, 2, 4)
SHAPE(soft_64x2, SOFT, 36, 64, 2, 4)

[shader("closesthit")]
void hit(inout Payload p, TriangleAttributes a)
{
    p.words.x = 1;
}

[shader("miss")]
void miss(inout Payload p)
{
    p.words.x = 0;
}

// Training: `count` samples, squared error against a smooth function of the inputs. Gradients are
// scaled by `scale / count` and added up in half floats.
static const int TI = 36;
static const int TO = 4;

[ForceInline]
half target_of(uint h, int k)
{
    float a = float(input_of(h, 3 * k)) + 0.5 * float(input_of(h, 3 * k + 1)) * float(input_of(h, 3 * k + 2));
    return half(0.5 + 0.5 * sin(2.0 * a));
}

[ForceInline]
void train<let H : int, let L : int>(uint i)
{
    if (i >= root.count)
        return;
    uint h = hash(i ^ root.seed);
    Net n = *root.net;
    CoopVec<half, TI> x;
    [ForceUnroll]
    for (int k = 0; k < TI; k++)
        x[k] = input_of(h, k);
    CoopVec<half, H> a[L];
    a[0] = relu(layer<H, TI>(x, root.train, n.at(n.train_w, 0), n.at(n.train_b, 0), CT::Float16, ML::TrainingOptimal));
    [ForceUnroll]
    for (int l = 1; l < L; l++)
        a[l] = relu(layer<H, H>(a[l - 1], root.train, n.at(n.train_w, l), n.at(n.train_b, l), CT::Float16, ML::TrainingOptimal));
    let y = layer<TO, H>(a[L - 1], root.train, n.at(n.train_w, L), n.at(n.train_b, L), CT::Float16, ML::TrainingOptimal);
    CoopVec<half, TO> dy;
    float loss = 0;
    [ForceUnroll]
    for (int k = 0; k < TO; k++)
    {
        float e = float(y[k]) - float(target_of(h, k));
        loss += e * e;
        dy[k] = half(2.0 * e * root.scale / float(root.count));
    }
    root.out[i] = loss;
    coopVecOuterProductAccumulate<half, TO, H>(dy, a[L - 1], (void*)(root.grad + n.at(n.train_w, L)), 0, ML::TrainingOptimal, CT::Float16);
    coopVecReduceSumAccumulate<half, TO>(dy, (void*)(root.grad + n.at(n.train_b, L)));
    CoopVec<half, H> d = coopVecMatMul<half, H, TO>(dy, CT::Float16, (void*)(root.train + n.at(n.train_w, L)), CT::Float16, ML::TrainingOptimal, true, 0);
    [ForceUnroll]
    for (int l = L - 1; l >= 0; l--)
    {
        [ForceUnroll]
        for (int k = 0; k < H; k++)
            d[k] = a[l][k] > half(0) ? d[k] : half(0);
        if (l == 0)
            coopVecOuterProductAccumulate<half, H, TI>(d, x, (void*)(root.grad + n.at(n.train_w, 0)), 0, ML::TrainingOptimal, CT::Float16);
        else
            coopVecOuterProductAccumulate<half, H, H>(d, a[l - 1], (void*)(root.grad + n.at(n.train_w, l)), 0, ML::TrainingOptimal, CT::Float16);
        coopVecReduceSumAccumulate<half, H>(d, (void*)(root.grad + n.at(n.train_b, l)));
        if (l > 0)
            d = coopVecMatMul<half, H, H>(d, CT::Float16, (void*)(root.train + n.at(n.train_w, l)), CT::Float16, ML::TrainingOptimal, true, 0);
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void train_64x2(uint3 id: SV_DispatchThreadID)
{
    train<64, 2>(id.x);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void train_64x3(uint3 id: SV_DispatchThreadID)
{
    train<64, 3>(id.x);
}

// Adam on every half of the training copy, whose masters are floats in the same order. Clears the
// gradients.
[shader("compute")]
[numthreads(64, 1, 1)]
void adam(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= root.count)
        return;
    half* g = (half*)root.grad;
    half* w = (half*)root.train;
    float grad = float(g[i]) / root.scale;
    g[i] = half(0);
    float m = lerp(grad, root.moments[2 * i], 0.9);
    float v = lerp(grad * grad, root.moments[2 * i + 1], 0.999);
    root.moments[2 * i] = m;
    root.moments[2 * i + 1] = v;
    float t = float(root.step);
    float rate = 2e-3 * sqrt(1 - pow(0.999, t)) / (1 - pow(0.9, t));
    float p = root.master[i] - rate * m / (sqrt(v) + 1e-8);
    root.master[i] = p;
    w[i] = half(p);
}
