// A block of the network: a 3x3 convolution, two 1x1 ones that expand and project its channels, and
// one for the features the filter reads. Every layer but the last multiplies unsigned 8-bit
// activations by signed 8-bit weights, sums exactly in 32 bits, then scales, offsets, rounds to
// even and clamps to 8 bits, which is also its ReLU.
//
// A workgroup takes a tile of WIDTH x HEIGHT pixels through all of the block's layers, which it
// keeps in SHARED_WORDS words of shared memory. There an activation is its code less 128, a signed
// byte: devices multiply two signed bytes at least as fast as mixed ones. `Finish::correction` adds
// what that takes away.
//
// A kernel defines those two and its THREADS, then includes this, and runs `run_block` with its way
// to multiply.

// Blocks of 32 input channels.
[vk::constant_id(0)] const uint INPUT = 4;
// Channels of each convolution, in words of four; 0 leaves one out.
[vk::constant_id(1)] const uint SPATIAL = 24;
[vk::constant_id(2)] const uint EXPANDED = 48;
[vk::constant_id(3)] const uint PROJECTED = 24;
[vk::constant_id(4)] const uint FEATURES = 0;
// 1 adds the skip connection to the source, which has half the block's resolution.
[vk::constant_id(5)] const uint DECODES = 0;
// 1 stores each 2 x 2 pixels' greatest codes.
[vk::constant_id(6)] const uint POOLS = 0;
// Words of shared memory the block's layers take, `Block::shared_words`.
[vk::constant_id(7)] const uint SHARED_WORDS = 4096;

static const uint PIXELS = WIDTH * HEIGHT;
// The tile with the pixels around it.
static const uint HALO_WIDTH = WIDTH + 2;
static const uint HALO_PIXELS = HALO_WIDTH * (HEIGHT + 2);

ORR_ROOT(BlockRoot);

static const uint ZERO = 0x80808080;

// The source with its halo, then the expansion in its place, or the features of a block without
// one; behind it the 3x3 convolution's codes, then the projection's.
groupshared uint words[SHARED_WORDS];

// Pixels in shared memory: rows of `width`, whose first `blocks` * 32 channels are at `base`. A row
// holds 32 channels of all its pixels, then the next 32, so that the bytes a matrix takes from a row
// lie together.
struct Tile
{
    uint base;
    uint width;
    uint blocks;

    // Where channels `4 * word` on of a pixel are.
    [ForceInline]
    uint at(uint x, uint y, uint word)
    {
        return base + ((y * blocks + word / 8) * width + x) * 8 + word % 8;
    }
}

// Whether the expansion is what the block puts out and its features read.
static const bool ENDS_WIDE = EXPANDED != 0 && PROJECTED == 0;
// The features' words, whose channels are stored in blocks of 32 too.
static const uint FEATURE_WORDS = (FEATURES + 7) / 8 * 8;
static const uint BEHIND = max(HALO_PIXELS * INPUT * 8, PIXELS * max(EXPANDED, ENDS_WIDE ? 0 : FEATURE_WORDS));

// Functions, because Slang makes no valid constant of a struct with a specialization constant.
Tile source()
{
    return { 0, HALO_WIDTH, INPUT };
}

Tile narrow()
{
    return { BEHIND, WIDTH, SPATIAL / 8 };
}

Tile wide()
{
    return { 0, WIDTH, EXPANDED / 8 };
}

Tile feature_codes()
{
    return { ENDS_WIDE ? BEHIND : 0, WIDTH, FEATURE_WORDS / 8 };
}

uint2 block_extent()
{
    return uint2(root.width, root.height);
}

uint4 add_saturated(uint4 a, uint4 b)
{
    uint4 low = (a & 0x00FF00FF) + (b & 0x00FF00FF);
    uint4 high = ((a >> 8) & 0x00FF00FF) + ((b >> 8) & 0x00FF00FF);
    // A carry out of a byte fills it.
    low |= (low & 0x01000100) - ((low & 0x01000100) >> 8);
    high |= (high & 0x01000100) - ((high & 0x01000100) >> 8);
    return (low & 0x00FF00FF) | ((high & 0x00FF00FF) << 8);
}

// 16 channels of the block's input at `p`, 0 outside the image.
uint4 input(int2 p, uint part)
{
    uint2 extent = block_extent();
    if (any(p < 0) || any(p >= int2(extent)))
        return 0;
    uint2 at = uint2(p);
    if (DECODES == 0)
        return root.source[activation_index(extent, at, part)];
    return add_saturated(root.source[activation_index(extent / 2, at / 2, part)], root.skip[activation_index(extent, at, part)]);
}

uint4 load_words(uint at)
{
    return uint4(words[at], words[at + 1], words[at + 2], words[at + 3]);
}

uint4 greatest(uint4 a, uint4 b)
{
    uint4 r;
    [ForceUnroll]
    for (uint i = 0; i < 4; ++i)
        r[i] = bit_cast<uint>(max(bit_cast<int8_t4>(a[i]), bit_cast<int8_t4>(b[i])));
    return r;
}

// Stores the codes of `narrow`.
void store_codes(uint2 origin, uint t)
{
    uint parts = SPATIAL / 4;
    uint2 extent = POOLS != 0 ? block_extent() / 2 : block_extent();
    uint width = POOLS != 0 ? WIDTH / 2 : WIDTH;
    uint pixels = POOLS != 0 ? PIXELS / 4 : PIXELS;
    origin = POOLS != 0 ? origin / 2 : origin;
    for (uint i = t; i < pixels * parts; i += THREADS)
    {
        uint part = i % parts;
        uint2 offset = uint2((i / parts) % width, (i / parts) / width);
        uint2 p = origin + offset;
        if (any(p >= extent))
            continue;
        uint4 codes;
        if (POOLS != 0)
        {
            uint at = narrow().at(offset.x * 2, offset.y * 2, part * 4);
            uint below = at + WIDTH * SPATIAL;
            codes = greatest(
                greatest(load_words(at), load_words(at + 8)),
                greatest(load_words(below), load_words(below + 8)));
        }
        else
        {
            codes = load_words(narrow().at(offset.x, offset.y, part * 4));
        }
        root.output[activation_index(extent, p, part)] = codes ^ ZERO;
    }
}

// Channel `4 * f + 2 * y + x` of a pixel is feature `f` of its pixel (x, y) at twice the resolution.
void store_features(uint2 origin, uint t)
{
    uint parts = (FEATURES + 15) / 16;
    uint2 extent = block_extent() * 2;
    for (uint i = t; i < PIXELS * 4 * parts; i += THREADS)
    {
        uint part = i % parts;
        uint corner = (i / parts) % 4;
        uint pixel = i / parts / 4;
        uint2 p = origin + uint2(pixel % WIDTH, pixel / WIDTH);
        if (any(p >= block_extent()))
            continue;
        p = p * 2 + uint2(corner & 1, corner >> 1);
        uint4 codes = 0;
        [ForceUnroll]
        for (uint f = 0; f < 16; ++f)
        {
            uint word = part * 16 + f < FEATURES ? words[feature_codes().at(pixel % WIDTH, pixel / WIDTH, part * 16 + f)] : 0;
            codes[f / 4] |= ((word >> (corner * 8)) & 0xFF) << ((f & 3) * 8);
        }
        root.features[(part * extent.y + p.y) * extent.x + p.x] = codes;
    }
}

enum Kind
{
    // Puts out codes.
    Codes,
    // The same, of the sum with the codes in the output's place.
    Residual,
    Features,
}

// Turns the sums of channels `4 * word` on of a pixel into the word `at`.
void finish(Kind kind, Finish f, int4 sum, uint at)
{
    precise float4 v = float4(sum) * f.scale;
    v = v + f.bias;
    if (kind == Kind::Features)
    {
        words[at] = pack_bytes(uint4(feature_code(v.x), feature_code(v.y), feature_code(v.z), feature_code(v.w)));
        return;
    }
    if (kind == Kind::Residual)
    {
        precise float4 residual = float4((uint4(words[at] ^ ZERO) >> uint4(0, 8, 16, 24)) & 0xFF) * root.layers.residual;
        v = v + residual;
    }
    words[at] = pack_bytes(uint4(clamp(rint(v), 0.0, 255.0))) ^ ZERO;
}

// How a kernel runs a layer.
interface ILayer
{
    // Puts out `outputs` words of `c` for each pixel of the tile. `TAPS` is the size of `c`'s kernel.
    static void run<let TAPS : int>(Convolution c, Kind kind, uint t, Tile from, uint outputs, Tile to);
}

void run_block<L : ILayer>(uint2 group, uint t)
{
    uint2 origin = group * uint2(WIDTH, HEIGHT);
    for (uint i = t; i < HALO_PIXELS * INPUT * 2; i += THREADS)
    {
        uint part = i % (INPUT * 2);
        uint pixel = i / (INPUT * 2);
        int2 p = int2(origin) + int2(pixel % HALO_WIDTH, pixel / HALO_WIDTH) - 1;
        uint4 codes = input(p, part) ^ ZERO;
        uint at = source().at(pixel % HALO_WIDTH, pixel / HALO_WIDTH, part * 4);
        [ForceUnroll]
        for (uint k = 0; k < 4; ++k)
            words[at + k] = codes[k];
    }
    GroupMemoryBarrierWithGroupSync();

    Layers* layers = root.layers;
    L::run<3>(layers.spatial, Kind::Codes, t, source(), SPATIAL, narrow());
    GroupMemoryBarrierWithGroupSync();
    if (EXPANDED != 0)
    {
        L::run<1>(layers.expand, Kind::Codes, t, narrow(), EXPANDED, wide());
        GroupMemoryBarrierWithGroupSync();
    }
    if (PROJECTED != 0)
    {
        L::run<1>(layers.project, Kind::Residual, t, wide(), PROJECTED, narrow());
        GroupMemoryBarrierWithGroupSync();
    }
    if (!ENDS_WIDE)
        store_codes(origin, t);
    if (FEATURES != 0)
    {
        L::run<1>(layers.feature, Kind::Features, t, ENDS_WIDE ? wide() : narrow(), FEATURES, feature_codes());
        GroupMemoryBarrierWithGroupSync();
        store_features(origin, t);
    }
}
