// What the neural radiance cache holds (`orr_lighting.neural_cache`).
module neural_tables;

import orr_shaders.abi;
import orr_lighting.nn;

[Host] public static const uint NEURAL_LEVELS = 6;
[Host] public static const uint NEURAL_FEATURES = 4;
// The features, normal, mirror direction, view direction, view cosine, roughness, specular share,
// albedo and a constant.
[Host] public static const uint NEURAL_INPUTS = 40;
[Host] public static const uint NEURAL_WIDTH = 32;
[Host] public static const uint NEURAL_OUTPUTS = 4;
// Hidden layers.
[Host] public static const uint NEURAL_LAYERS = 2;

// `NeuralCacheGpu.mode`.
// View paths end in the network at surfaces the world cache can't take.
public static const uint NEURAL_NARROW = 1 << 0;
// And at those it can.
public static const uint NEURAL_BROAD = 1 << 1;
// Update paths too.
public static const uint NEURAL_UPDATES = 1 << 2;
// The network answers with the light itself, not over the albedo, from the position, the geometric normal
// and the view alone, so a hit needs no material for it.
public static const uint NEURAL_RAW = 1 << 3;

// Paths take the world cache's light where a settled cell holds it, and the network's elsewhere.
public static const uint NEURAL_FILL = 1 << 11;
// Under sparse paths, the paths that go on past what a cell answers teach the table, as few view paths
// that end in the world cache do otherwise.
public static const uint NEURAL_FULL_TEACHES = 1 << 12;
// It learns the light that views' first vertices take from their rough reflections' rays, and answers
// for the paths that `NeuralCacheGpu.gloss_share` ends there.
[Host] public static const uint NEURAL_GLOSS = 1 << 10;
// It learns the light that views' first vertices take from their diffuse lobes' rays, and answers for
// the paths that `ViewLighting::bounce_percent` ends there.
public static const uint NEURAL_BOUNCE = 1 << 4;
// It learns that light by its direction too, and views' first vertices take each diffuse ray from
// `NeuralCacheGpu.guide` draws in proportion to it.
public static const uint NEURAL_GUIDE = 1 << 5;
// A table of means by place takes the part of the network in NEURAL_BOUNCE, for comparison: every
// diffuse bounce adds to it.
public static const uint NEURAL_TABLE = 1 << 6;
// Its lookups blend all the voxel sizes by how many bounces each holds.
public static const uint NEURAL_TABLE_BLEND = 1 << 7;
// A bounce adds at most `NeuralCacheGpu.brightest` times what the table holds there to its voxels, and
// the rest to a wider one. Every lookup in that adds its share of the rest, by what it has itself.
public static const uint NEURAL_TABLE_SPREAD = 1 << 8;
// A table of how often places see each light: a view's path takes most of its shadow rays for what
// they would find where nearly all before them found the same (`shadow_known`).
public static const uint NEURAL_SHADOWS = 1 << 13;
// So do the world cache's update paths.
public static const uint NEURAL_SHADOWS_UPDATES = 1 << 14;
// Paths' light candidates are resampled by how often the place sees each light, too.
public static const uint NEURAL_SHADOWS_PICK = 1 << 15;
[Host] public static const uint SHADOW_CELLS = 1 << 22;
public static const uint SHADOW_KEY = 0xfff00000u;
// The rays a place holds for a light before their word is taken, and before it halves them.
public static const uint SHADOW_NEED = 32;
public static const uint SHADOW_MOST = 512;
// It holds only the light from past `NeuralCacheGpu.near` edges of a voxel. Every bounce's ray is
// traced, and the path ends in the table where it meets nothing nearer.
public static const uint NEURAL_TABLE_FAR = 1 << 9;
// The table keeps each voxel's key, mean and count together, and a bounce adds to two of the voxel
// sizes: always NEURAL_TABLE_BLEND, and no NEURAL_TABLE_FAR. With NEURAL_TABLE_SPREAD the wider voxel
// takes the place of the largest size.
[Host] public static const uint NEURAL_TABLE_PACKED = 1 << 16;
[Host] public static const uint TABLE_REGIONS = 1 << 16;
// Of NEURAL_TABLE_PACKED, for its times of 4 frames, as TABLE_LIFE.
public static const uint PACKED_LIFE = 32;
// To time its parts: lookups read nothing, or bounces add nothing.
public static const uint NEURAL_TABLE_UNREAD = 1 << 17;
public static const uint NEURAL_TABLE_UNTAUGHT = 1 << 18;
// Views' paths take two of their first vertex's light candidates, each with a shadow ray.
public static const uint NEURAL_SECOND = 1 << 19;
// Each from half of the candidates.
public static const uint NEURAL_HALVES = 1 << 20;
// A view's jobs whose straight way solid glass blocks look for light through it as often as their
// place's jobs find any (`walk_chance`).
public static const uint NEURAL_WALKS = 1 << 21;
// Set in the light of the cells of `shadow_cell` that count those searches.
public static const uint SHADOW_SEARCHES = 1 << 30;
// Keeps for each pixel the first surface past its layers and mirrors, and the light it sent (`FirstHit`).
[Host] public static const uint NEURAL_KEEPS_FIRST = 1 << 23;
// One pixel of each block of `NeuralCacheGpu.first_block` traces its whole path, which teaches the
// network the light its first surface past layers and mirrors sends. The network answers for the others,
// whose paths end there.
[Host] public static const uint NEURAL_FIRST = 1 << 24;
// Of NEURAL_FIRST: where the camera sees a surface smoother than `NeuralCacheGpu.first_past` itself, those paths end past its shadow ray and
// caustics, and the network answers for the light past them.
public static const uint NEURAL_FIRST_PAST = 1 << 25;
// A view's light candidates count `NeuralCacheGpu.unreached` as much where their light reached none of
// their tile's vertices in the last frame.
public static const uint NEURAL_HINTS = 1 << 22;
// Of two launches a frame of a view's paths the first alone takes the first vertices' light, twice.
public static const uint NEURAL_ONCE = 1 << 26;
// Neighboring pixels of a view share their samples' sequence.
public static const uint NEURAL_SHARE = 1 << 27;
// Voxel sizes a table's point adds to, one twice the last.
public static const uint TABLE_LEVELS = 4;
[Host] public static const uint TABLE_CELLS = 1 << 23;
// Pairs of cells past those, one for each wider voxel of NEURAL_TABLE_SPREAD.
[Host] public static const uint TABLE_WIDE_PAIRS = 1 << 18;
[Host] public static const uint TABLE_ALL_CELLS = TABLE_CELLS + 2 * TABLE_WIDE_PAIRS;
// A voxel no bounce started in for this many times 16 frames gives its cell to another.
public static const uint TABLE_LIFE = 8;
// In place of a cell: the voxel has none.
public static const uint TABLE_NONE = 0xffffffff;
// The most a place takes of a wider voxel's light, over what the voxel holds on average.
public static const float TABLE_SHARE = 4.0;
// Bounces a voxel holds before a lookup takes it.
public static const float TABLE_NEED = 64.0;
// Pixels whose bounces add to the table.
[Host] public static const uint TABLE_COLUMNS = 2048;
[Host] public static const uint TABLE_ROWS = 1152;
// The roughness of a query for the light from the direction `NeuralQuery.view`.
public static const float NEURAL_TOWARD = -2.0;
// The roughness of a query for a diffuse lobe's incoming light, over its cosine density.
public static const float NEURAL_INCOMING = -1.0;
// Pixels whose bounces the network may train on, each with a word in `NeuralCacheGpu.bounces`, and as
// many words again for its direction.
[Host] public static const uint NEURAL_BOUNCE_COLUMNS = 2048;
[Host] public static const uint NEURAL_BOUNCE_ROWS = 1152;
public static const uint NEURAL_BOUNCE_GUIDES = NEURAL_BOUNCE_COLUMNS * NEURAL_BOUNCE_ROWS;
// In a pixel's word: the path's light is for training alone.
public static const uint NEURAL_HIDDEN = 1u << 31;
// There: the table answers for the path once its ray is traced.
public static const uint NEURAL_ASKED = 1u << 30;
// There: the path goes on for the world cache alone.
public static const uint NEURAL_SILENT = 1u << 29;

// What a path leaves of a vertex for training.
public struct NeuralSample
{
    uint entry[NEURAL_LEVELS];
    uint view;                   // `oct_encode_snorm16`, away from the surface
    uint normal;
    float3 light;                // that the vertex sent the path, over its albedo, nits
    uint albedo;                 // rgb9e5
    uint lobe;                   // half floats of the roughness and the specular share
    uint set;                    // 1 once `light` is written
    uint2 fix;                   // its `NeuralQuery.fix`
}

// Cells of the table that corrects the network's answers by place, and doublings of its two voxel
// sizes from the finest of the features.
[Host] public static const uint FIX_CELLS = 1 << 20;
public static const int FIX_FINE = 1;
public static const int FIX_COARSE = 4;

// The first surface a view's path met past the layers and mirrors in front of it.
public struct FirstHit
{
    float3 position;             // render space
    uint normal;                 // `oct_encode_snorm16`
    float3 through;              // the path's throughput there
    uint view;                   // `oct_encode_snorm16`, away from the surface
    float3 before;               // the light the path held there
    uint frame;                  // `PathRoot.frame`, plus 1
    float3 light;                // the light the path came to, of which the surface sent what is past `before`
    uint roughness;              // a half
    float3 settled;              // that light once the shadow ray of a path's first vertex was in
    uint geometric;              // `oct_encode_snorm16`
    uint diffuse;                // rgb9e5
    uint specular;               // rgb9e5
    uint kind;                   // opaque surfaces met so far in the low 8 bits, FIRST_*
    uint _pad0;
}
// Of `FirstHit.kind`: the path goes on from it by a mirror's ray, so the next surface takes its place.
public static const uint FIRST_MIRROR = 1 << 8;
// The path's light is in.
[Host] public static const uint FIRST_LIT = 1 << 9;

// The network answers for the light past `FirstHit.settled` alone.
public static const uint FIRST_PAST = 1 << 10;

// The sides of the pixel tiles that weigh the network's answers for first surfaces, and their rows and
// columns.
public static const uint FIRST_TILE = 16;
public static const float FIRST_KEEP = 0.75;
// The sides of a first surface's groove are looked for as many pixels away as the view has of these rows,
// and pixels' widths of depth that darken it in full.
public static const uint GROOVE_ROWS = 180;
public static const float GROOVE_DEPTH = 0.05;
[Host] public static const uint FIRST_TILE_COLUMNS = 256;
[Host] public static const uint FIRST_TILE_ROWS = 144;

// The whole paths of a tile of a view: the sums of their light's luminance, of the network's answers there
// and of the square of the difference, all over the answer, and how many.
public struct FirstTile
{
    float4 now;                  // of this frame
    float4 late;                 // of the ones before, each counting FIRST_KEEP of the next
    float4 slow;                 // of those, each counting most of the next, as `late` does for a while after the lights change
}

public struct NeuralState
{
    uint offered;                // vertices of this frame's update paths
    uint taken;                  // samples written, before the cap
    float accept;                // the chance a vertex is kept
    float scale;                 // network units per nit
    uint step;                   // training steps so far
    uint batch;                  // samples a step
    uint touched;                // entries this step's samples read
    uint count;                  // samples this frame trains on
    float log_sum;               // sum of the samples' log luminance
    float log_count;
    float loss;                  // sum of the last step's losses
    float ratio;                 // what this frame changed `scale` by
}

// A block of wide voxels of NEURAL_TABLE_PACKED, whose bounces of late tell where the lights changed.
public struct TableRegion
{
    // This frame's bounces: the sums of their light, of what the table held for them and of the square
    // of the difference, and how many.
    float4 now;
    // The same of the frames before, each counting less than the next: over `drift_frames`, and over
    // REGION_FAST.
    float4 late;
    float4 fast;
    float ratio;                 // what the table's light is multiplied by to be today's
    float more;                  // the light to add to that
    uint fades;                  // whether what its voxels hold is of the past
    uint _pad0;
}

public struct NeuralCacheGpu
{
    NetGpu* net;
    half4* features;             // `entry_mask` + 1, running means
    NeuralSample* samples;       // `capacity`
    NeuralState* state;
    uint entry_mask;
    uint capacity;
    int base_log2;               // log2 of the finest voxel's edge in m, within `lod_scale` m
    float lod_scale;
    uint mode;                   // NEURAL_*
    float smoothest;             // paths don't end in the network at narrow lobes of less roughness
    float trust;                 // bounces the table holds where none need tracing
    uint guide;                  // draws that a diffuse ray is taken from
    // Per pixel of a view the sample of its bounce plus 1, and then that of its direction.
    uint* bounces;
    float4* table;               // TABLE_ALL_CELLS sums of light, and in w how many
    uint* keys;                  // whose voxel each cell is, and in the low 8 bits when a bounce last started there
    uint4* starts;               // two per pixel: the cells of its bounce; its throughput and how far is near as halves, two past the wide voxel's cells (1 for none), and marks
    // Bounces a voxel of the finest size holds before each new one takes an old one's place. The next
    // larger size holds four times as many, for its four times as many pixels.
    float most;
    float shadow_keep;           // the share of the known shadow rays that is traced all the same
    float walk_gain;             // times the root of a place's share of walks that find light: a walk's chance
    float walk_least;            // but at least this
    uint* shadows;               // SHADOW_CELLS: a key, the rays traced and those that met nothing
    int shadow_size;             // how many times a shadow cell's size doubles from the finest voxel
    float brightest;
    // How many times the size doubles from the finest voxel to that of the light above `brightest`.
    uint wide;
    float near;
    uint now;                    // sixteens of frames, in 8 bits
    float need;                  // bounces' worth of the next larger voxel's mean that a voxel's blend holds
    // Per cell the sums of the network's answers to samples there, and in w how many, then of the samples,
    // and in w of the squared differences in luminance.
    float4* fix_sums;
    half4* fixes;                // what an answer there is multiplied by, with 1 in w once known
    float fix_need;              // samples a cell's correction is held back by; 0 for no corrections
    float fix_most;              // samples it remembers
    float gloss;                 // the least roughness of the reflections NEURAL_GLOSS takes
    float gloss_share;           // of their rays that are traced
    TableRegion* regions;        // TABLE_REGIONS
    // Deviations by which a region's bounces of late must differ from the table before lookups follow
    // them; 0 to never. Below 0, frames after which all that voxels hold counts half.
    float drift;
    float drift_frames;          // until a bounce counts half among those of late
    uint frame;
    uint hides;                  // whether one in 16 of the paths it answers for goes on to train on
    float step;                  // what `change` multiplies the table's light by
    float known;                 // bounces the largest voxel must hold for the table to answer
    float unreached;
    // A second launch of a frame runs in tiles where light reached less than this share of the surfaces.
    float again;
    float first_past;            // the specular roughness below which NEURAL_FIRST_PAST leaves surfaces their shadow rays
    float first_sure;            // deviations by which a tile's paths must differ from the answers to move them; 0 to never
    // Per pixel of a view the shadow job of NEURAL_SECOND in three words: where it starts, and red; its
    // target, and green; `frame` + 1 with whether the target is a direction in the top bit, 0 once
    // traced, its light and blue.
    uint4* seconds;
    FirstHit* first_hits;        // of NEURAL_KEEPS_FIRST, a pixel of the G-buffer each
    float mirror;                // the roughness below which a metal is a mirror there
    float first_groove;          // the share of the light around it that a first surface in a groove a few pixels wide goes without
    FirstTile* first_tiles;      // FIRST_TILE_ROWS rows of FIRST_TILE_COLUMNS
}
