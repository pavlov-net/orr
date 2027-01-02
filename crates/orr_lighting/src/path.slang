// One path loop for every kind of path: a view's, from the first layer of a traced tile, the
// G-buffer's surface or a thin lens, the world cache's update paths and the caustic photons. A
// vertex runs next-event estimation by resampled importance sampling over the light set's mixture
// and traces one shadow ray for the winner, gathers the caustic photons' light by its diffuse
// lobes, then samples its BSDF, phase function or way out, and its ray goes through the scene's
// PTLAS, seeing opaque and dielectric geometry alike; BSDF rays add the environment, directional
// discs, emission and sphere and rect light proxies they reach, weighted against next-event
// estimation by the balance heuristic with densities taken from the vertex the ray left. Shadow
// rays end at solid glass and at every thin wall but an ideal window, so light that bends on its
// way comes by BSDF rays, or as a caustic by the photons (`caustics.slang`); a directional light's
// through the surfaces of solid glass comes by manifold next-event estimation along its bent way
// too (`path.manifold`), and the photons and BSDF rays leave it what it finds. Hits shade
// through the kernel's linked surface with a `HitContext`. Paths may end in the scene's world
// cache; the cache's update paths trace the same loop and add what each vertex scattered to its
// cell.
// Radiance is written pre-exposed. Each pixel also writes its light feedback, one of the lights
// that added to its path, for the next frame's light selection and local samplers.
//
// A presence layer passes a ray on with probability 1 - opacity; a dielectric picks reflection or
// refraction by Fresnel per path. Nested dielectrics keep an interior list of material ids,
// innermost last: the IOR outside an interface is the innermost other entry's, so glass in water
// refracts against water. Where solids overlap, the material of the highest priority is there and
// rays go straight through the surfaces of the others (`passes_hidden`). Further layer hits are
// path vertices up to `dielectric_depth`, or behind a matte surface BLURRED_DIELECTRIC_DEPTH, past
// which the path goes straight on through dielectrics. Segments inside an interior take its Beer
// transmittance; a scattering interior takes one distance sample per segment. Where the segment
// scatters less than once on average, a scatter
// there shades by next-event estimation within the interior, the Henyey-Greenstein phase function
// and the world cache for the rest. Elsewhere it starts a walk, as subsurface
// materials do, that reflects back or refracts out of the surface by Fresnel on the triangle's
// plane; the way out gathers the light it reaches, and outside the reference next-event
// estimation there the lights, taking the radiance inside as uniform. A camera inside a medium starts from `camera_medium`,
// flipped at each surface between the eye and the near plane; media apply gives its camera segment
// from the froxels, and only without them, as under the reference, a distance sample here does.
module path;

import orr_shaders.packing;
import orr_shaders.abi;
import orr_shaders.math;
import orr_color.luminance;
import orr_shaders.random;
import orr_shaders.sampling;
import orr_shaders.trace;
import orr_shaders.pipeline;
import orr_shaders.hits;
import orr_pack.mesh;
import orr_scene.hit;
import orr_scene.producer;
import orr_scene.visibility;
import orr_lighting.bsdf;
import orr_lighting.hair;
import orr_lighting.media;
import orr_lighting.environment;
import orr_scene.lights;
import orr_lighting.light_sampling;
import orr_lighting.world_cache;
import orr_lighting.subsurface;
import orr_lighting.shadow;
import orr_lighting.openpbr;
import orr_lighting.interiors;
import orr_lighting.froxels;
import orr_lighting.rays;
import orr_lighting.spectrum;
import orr_lighting.caustics;
import orr_lighting.specialize;

// `PathRoot.mode`: what the radiance image holds.
public static const uint PATH_FULL = 0;
public static const uint PATH_DIRECT = 1;       // light reaching the first vertex directly
public static const uint PATH_INDIRECT = 2;     // everything else, emission seen at x1 left out
public static const uint PATH_NEE_ONLY = 3;     // light through next-event estimation alone
public static const uint PATH_BSDF_ONLY = 4;    // light through BSDF rays alone
public static const uint PATH_RAYS = 5;         // rays traced in r, 1 in g where radiance was not finite
public static const uint PATH_ORIGIN_BIAS = 6;  // x1's ray origin offset in m, in r
public static const uint PATH_CACHE = 7;        // the cache's radiance at x1, as a path ending there adds it
public static const uint PATH_CACHE_LOD = 8;    // x1's cache level in r, 1 in g where a resolved cell answers, a hash of the cell in b
public static const uint PATH_SUBSURFACE = 9;   // light leaving through the path's subsurface walk
public static const uint PATH_CAUSTICS = 10;    // what x1 gathers of the caustic photons' light

// `PathRoot.dielectric_flags`.
static const uint DIELECTRIC_REFERENCE = 1 << 0;   // the accumulation reference: scatter on every interior segment, no cache
public static const uint DIELECTRIC_DEBUG_LAYER = 1 << 1; // the radiance shows the first layer's shares
public static const uint DIELECTRIC_DISPERSION = 1 << 2;  // dispersive materials split paths by wavelength
public static const uint DIELECTRIC_FROST = 1 << 3;       // the view keeps each pixel's `background`
// The reference's paths fly through the linked medium: the kernels link one. The pipeline that
// may meet everything is compiled with a medium the kernels may not link, and its paths draw no
// flight there, so it renders as the scene's own pipeline does.
static const uint DIELECTRIC_LINKED_MEDIUM = 1 << 4;
// The layers a real-time path scatters at, at most, before it goes straight on through solid glass
// once its cone spreads by BLURRED_SPREAD or more, `dielectric_depth` where that is less. A matte
// surface blurs away how light bends behind more glass, while in a scene of many glasses those
// layers are most of a path's vertices. A smoother metal still shows it, and at a sharp mirror the
// denoiser's guides follow `dielectric_depth`.
public static const uint BLURRED_DIELECTRIC_DEPTH = 8;
public static const float BLURRED_SPREAD = 0.5;

// `PathRoot.cache_flags`: paths may end in the world cache.
[Host] public static const uint CACHE_TERMINATE = 1 << 0;
// A view's sparse paths (`ViewLighting::sparse_paths`, under MAY2_SPARSE_PATHS): a full path
// (LIGHT_FULL_PATHS, `full_feeds`) feeds the cells of the opaque vertices it meets as an update path
// does, and every other pixel's path may end where its first bounce ray meets a surface whose world
// cache cell holds settled premultiplied light (`sparse_end`).
[Host] public static const uint CACHE_SPARSE = 1 << 1;
// Under sparse paths, the roughness from which a bounce ray that left a specular lobe ends early
// wherever its cell has settled, once it is longer than CACHE_MIN_RAY_CELLS cells. A smoother
// lobe's ray, where its footprint is narrower than the cell, goes on more often the smoother the
// lobe, at a mirror always: ORCA gives such pixels full paths by the same ramp.
public static const float SPARSE_ROUGHNESS = 0.5;

// `PathRoot.light_flags`: the view dispatch counts each pixel's light feedback into the
// scene's selection.
[Host] public static const uint LIGHT_FEEDBACK_COUNT = 1 << 0;
// The accumulation reference takes the environment by its paths' rays alone: its exact radiance
// is a draw (`EnvironmentData::DRAWN`) that next-event estimation at every vertex would pay for.
[Host] public static const uint LIGHT_ENVIRONMENT_BY_RAYS = 1 << 2;
// The root's launch runs the full paths of its view alone, one pixel's of each block of pixels
// (`PathRoot.block`, `block_pixel`), and the view's other launch leaves their pixels out: under
// sparse paths or LIGHT_WALKS_APART. What only full paths do takes far longer than the rest of a
// path, and one such path among many others would leave its group idle meanwhile.
[Host] public static const uint LIGHT_FULL_PATHS = 1 << 3;
// The full paths of the root's view alone take the light that comes through the surfaces of solid
// glass by manifold next-event estimation, its walks' and that of the jobs it checks. They take it
// for every pixel of their block, and keep it apart for the others (`add_walked`), which the
// `block_light` kernel gives them once the paths ran. Every path takes the rest of the light, and
// tells the two apart alike (`path_tracks`). Of the directional, sphere and rect lights that a
// tracked ray meets (`PDF_TRACKED`), a path takes those no estimate owns. Only a full path can ask
// that, so another that meets one runs again (LIGHT_REPLAYS).
[Host] public static const uint LIGHT_WALKS_APART = 1 << 4;
// The root's launch runs again the view's paths that left a light a tracked ray met (`ReplayList`),
// with the same draws but through the full paths' pipeline and slots, where they can ask whether an
// estimate owns it. It adds such a light, where none does, to the path's own pixel, and nothing else.
// A full path doesn't take these lights for its block: few rays meet one, but each is so bright that,
// weighed for the whole block, it shows as a dot no filter spreads.
[Host] public static const uint LIGHT_REPLAYS = 1 << 5;
static const uint BLOCK_STREAM = 0x1B873593;

// `PathRoot.sss_flags`: only the first vertex walks.
[Host] public static const uint SSS_PRIMARY_ONLY = 1 << 0;
// `PathRoot.sss_flags`: only the first subsurface vertex of a path walks.
[Host] public static const uint SSS_FIRST_ONLY = 1 << 1;

// Outside the reference, subsurface surfaces whose light spreads less than this share of the ray
// cone's width shade their subsurface share as diffuse reflection instead of walking.
static const float WALK_FOOTPRINT = 0.25;

// Separates a walk's samples from the path's.
static const uint WALK_STREAM = 0x85EBCA6B;

// Separates the pixel subset's sample from the path's.
static const uint SUBSET_STREAM = 0x27D4EB2F;

// Separates the draw of the full path that feeds the world cache (`full_feeds`) from the others.
static const uint FEED_STREAM = 0x7ED558CD;

// Separates an update path's samples from the view path's of the same pixel.
public static const uint UPDATE_STREAM = 0x9E3779B9;

// Separates the background layer's samples from the view path's of the same pixel.
public static const uint DOF_STREAM = 0x165667B1;

// Separates the march of the sky a camera ray meets from the path's samples.
public static const uint SKY_STREAM = 0xC2B2AE3D;

// Seeds a path's draws of presence layers.
public static const uint LAYER_STREAM = 0x85EBCA6B;

// The stream of a dispersive path's hero wavelength.
static const uint WAVELENGTH_STREAM = 0xD3A2646C;

// Vertices of an update path that add samples to the cache.
static const uint UPDATE_VERTICES = 4;

// Segments at least this long, m, add the medium's in-scatter as well as its transmittance.
public static const float INSCATTER_SEGMENT = 500.0;

// Those past a layer or a scatter, or in front of what the camera sees in a mirror, add it at any
// length where the medium takes at least this share of the light, about what clear air takes over
// INSCATTER_SEGMENT. Where it takes less, some of them add as much more of it, so that no edge shows
// (`inscatter_chance`).
static const float INSCATTER_OPACITY = 0.01;

// The chance that such a segment adds the medium's in-scatter, which is weighed by 1 over it, by the
// segment's `transmittance`. Its floor bounds that weight for a medium that emits more than it
// absorbs.
public float inscatter_chance(float3 transmittance)
{
    return clamp((1.0 - luminance_rec2020(transmittance)) / INSCATTER_OPACITY, 1.0 / 16.0, 1.0);
}

// Next-event estimation on a metal smoother than this runs with probability roughness /
// `NEE_METAL_ROUGHNESS`; BSDF rays carry the rest.
static const float NEE_METAL_ROUGHNESS = 0.3;

// Where a launch's paths keep their state (`path.state`): every slot's PATH_HOT_WORDS hot words,
// laid out as `PathWords` says, and its record, of PATH_VIEW_RECORD_WORDS (a view's under sparse
// paths, PATH_SPARSE_VIEW_RECORD_WORDS, and a full path's, PATH_FULL_RECORD_WORDS and its feeds),
// PATH_UPDATE_RECORD_WORDS or PATH_PHOTON_RECORD_WORDS by its source, at a fixed stride; and where
// its pipeline's paths may reach them, its cold words (`path_cold_words` a slot) where they may
// meet a layer, an interior or a walk, its manifold words (path_manifold_words()) where they may
// walk one, PATH_CHAIN_WORDS words (`PathChain` and the gather its last vertex left) where they may
// gather caustic photons, its spectral words (`PathSpectral`) where they may split by wavelength,
// and a word a slot for what a debug view of the path's first vertex shows where its pipeline may
// show one; null elsewhere. A view's real-time paths that may split by wavelength also list their
// companions (`CompanionList`). One whose bounces run in launches of their own keeps its rays' hits
// in `bounces` and lists the paths that go on past them (`path_bounce`, `bounce_slots`), and one whose
// launches leave paths for another (`leaves_paths`) keeps what a raygen holds of a path there and
// lists the paths left (`path_packed`).
public struct LaunchHeader
{
    uint4* hot;
    uint4* cold;
    uint4* manifold;
    uint4* records;
    uint4* chain;
    uint4* spectral;
    uint4* debug;
    CompanionList* companions;
    uint4* bounces;
    RayList* bounce_list;  // PATH_BOUNCE_LAUNCHES lists of the paths that go on (`bounce_slots`), then their slots
    uint2* block_light;    // a view's full paths': a `BlockLight` a block, row by row, where they walk
    ReplayList* replays;   // a view's and its full paths', under LIGHT_WALKS_APART: those that run again
}

// The pixels whose paths left a light that a tracked ray met (LIGHT_REPLAYS): `count` of them, one
// a path at most, and the extent of each launch over them, `slots` apiece.
public struct ReplayList
{
    uint count;
    uint slots;
    RayList* extents;
    uint* pixels;  // x in the low 16 bits, y in the high
}

// The bounces of a view's paths that run in launches of their own at most, where any do. Paths that
// go on past them run in the loop of `view_paths`.
[Host] public static const uint PATH_BOUNCE_LAUNCHES = 4;

// Words a slot keeps of its path's bounce: the hit and the payload it is invoked with.
[Host] public static const uint PATH_BOUNCE_WORDS = 3;

// Words a slot keeps of a path that its group of threads leaves for another launch
// (`PathTrail.store`).
[Host] public static const uint PATH_PACKED_WORDS = 1;

// Launches over a view's companions at most, of a launch's slots each.
[Host] static const uint COMPANION_LAUNCHES = 32;

// The companion wavelengths of a view's pixels whose paths split (`PathSpectral.splits`), which
// run in launches of their own after the view's paths (COMPANIONS_*), so a split pixel's four
// wavelengths trace side by side and not one after another: `count` taken of `capacity` entries,
// and the extent of each launch over them, `slots` entries apiece. An entry holds its hero's
// item and its place among its pixel's companions (`companion_word`), which take entries one
// after another, then its start (`companion_start`), whose word of its hero's snapshot its run
// replaces with the light it gathered (`companion_own`). The heroes take `snapshot_count` of
// `snapshot_capacity` snapshots (`SNAPSHOT_*`) for their companions to start from; one past them
// goes on without its companions, and the view grows them to the count a frame asked for.
public struct CompanionList
{
    uint count;
    uint capacity;
    uint slots;
    uint snapshot_count;
    RayList extents[COMPANION_LAUNCHES];
    RayList resolve;  // the compute dispatch over all entries the launches ran
    uint2* entries;
    uint4* snapshots;
    uint snapshot_capacity;
    uint _pad;
}

public struct PathRoot
{
    SceneRoot* scene;
    ViewConstants* view;
    GBufferGpu* gbuffer;
    LightSetGpu* set;
    WorldCacheGpu* cache;
    // The view's local light samplers, `local_columns` per row of `LOCAL_TILE` pixel tiles;
    // null for none.
    LocalLights* local;
    RWImage2D<float4> radiance;  // at the G-buffer's extent: RGBA16F, the reference's RGBA32F
    // Light candidates a path's first vertex draws in the low 16 bits, and each later vertex in
    // the high 16 (`primary_candidates`, `bounce_candidates`).
    uint candidates;
    // A view's first lights (`FirstLight`), one per pixel at the G-buffer's extent, which its
    // paths' first vertices on the G-buffer take in place of their candidates; null for none.
    FirstLight* first_lights;
    // The bounces after which a path ends in the low 16 bits, and those after which one ends at a
    // strand of hair or a surface that a ray off one meets, no fewer, in the high 16
    // (`max_bounces`, `strand_bounces`).
    uint bounces;
    uint roulette_depth;         // Russian roulette ends paths from this bounce on
    uint mode;                   // PATH_*
    uint frame;
    uint seed;
    uint segment_steps;
    // The reference's lens: aperture radius, 0 for a pinhole, and focus distance in m. Its
    // view's x1 is traced from the lens through a jittered point of the pixel instead of read
    // from the G-buffer.
    float aperture_radius;
    float focus_distance;
    uint cache_flags;            // CACHE_*
    uint block;                  // pixels per side of the blocks that each run one update or full path, a power of two
    // RG32_UINT at the G-buffer's extent: per pixel, its light feedback (a feedback id or
    // NO_LIGHT) and x1's camera distance in m and what of the directional light x1 took reached it
    // (`fed_word`), 0 without x1.
    WImage2D<uint2> feedback;
    uint local_columns;
    // The view's layer memory (`layer_tile_bits`; null in a frame without layer guides, whose
    // pixels meet no layer and start in no interior), its froxels this frame (null for none), the
    // layer vertices a path may have, the dielectric whose interior holds the eye (MATERIAL_NONE
    // for none) and DIELECTRIC_* flags.
    LayerGuide* layers;
    FroxelVolume* froxels;
    uint dielectric_depth;
    uint camera_medium;
    uint dielectric_flags;
    // Subsurface walks: steps before a walk stops at its cap, the table of what it would yet
    // carry out, and SSS_* flags.
    uint sss_max_steps;
    SubsurfaceTableGpu* subsurface_table;
    uint sss_flags;
    // Share of surface pixels whose path runs, in (0, 1]; each runs with this probability
    // and divides its path's estimate by it.
    float pixel_fraction;
    // The background layer behind out-of-focus foreground, RGBA16F at the G-buffer's extent;
    // NONE leaves it out. Pixels whose `dof_mask` red channel holds a reverse-Z depth above 0
    // trace a second camera ray from the aperture disc of radius `dof_aperture` m, focused at
    // `*dof_focus` m along the view axis and starting past that depth, and its path.
    WImage2D<float4> dof_background;
    TextureIndex dof_mask;
    float* dof_focus;
    float dof_aperture;
    uint source;             // PATH_SOURCE_*: the paths this root runs
    // The view's overlay front words (`overlay_front_word`), null while off.
    uint64_t* overlay_front;
    // The caustic photons paths gather and photons deposit in; null for none, which leaves
    // every caustic to BSDF rays.
    CausticsGpu* caustics;
    // The share of the source's paths a launch runs: `slice_count` from `slice_base` on.
    uint slice_base;
    uint slice_count;
    // What the launch's source keeps for it: the `FroxelRoot` whose jobs the froxel source walks
    // (`froxel_walks`), or the `LearnedLightGpu` a view's paths leave light to; null for none.
    uint8_t* source_data;
    // The launch's slots and records.
    LaunchHeader* launch;
    // The G-buffer's width, and 2^(30 plus the width's bit length) / width rounded up: with it a
    // multiply and a shift divide an index below 2^30 by the width (`item_pixel`), as a divide by
    // a value known only at run time is a long instruction sequence on GPUs (Granlund and
    // Montgomery 1994, theorem 4.2; `pixel_divisor` in `view.rs`).
    uint width;
    uint width_multiplier;
    uint light_flags;            // LIGHT_*
    // Which of a view's launches this is: COMPANIONS_* where its paths may split by wavelength,
    // PATHS_* where one may leave paths for another, and the bounce, from 0, of one over a bounce,
    // which no paths of either kind run.
    uint launched;
}

// A pixel's front layer over the G-buffer: the top 24 bits of the reverse-Z device depth, so
// the larger word is the nearer layer whatever else it holds, then the 8-bit share of the
// pixel's light the layer itself gives (0 for an overlay fragment, whose share is the overlay's
// coverage) and half floats of the motion; 0 for no layer.
public uint64_t overlay_front_word(float depth, float2 motion, float weight)
{
    uint high = (asuint(depth) & 0xffffff00u) | pack_unorm8(weight);
    return (uint64_t(high) << 32) | uint64_t(pack_half2x16(motion));
}

public float overlay_front_depth(uint64_t word)
{
    return asfloat(uint(word >> 32) & 0xffffff00u);
}

public float overlay_front_weight(uint64_t word)
{
    return unpack_unorm8(uint(word >> 32));
}

public float2 overlay_front_motion(uint64_t word)
{
    return unpack_half2x16(uint(word));
}

// What the guide resolve takes of a pixel's first dielectric or presence layer.
public struct FirstLayerGuides
{
    float3 diffuse;
    float weight;            // of the layer against what the G-buffer holds
    float3 specular;
    float roughness;
    float3 normal;
    float depth;             // reverse-Z device depth of the dominant layer
    float2 motion;           // the dominant layer's, previous uv minus current uv
    float2 specular_motion;
    // m from the dominant layer to what its mirror reflection hits; infinite toward the sky.
    float specular_distance;
}

// What the layer guide dispatch leaves of a pixel: its first layer, as the half floats the guides'
// targets hold, and what its paths and its media read.
public struct LayerGuide
{
    uint2 diffuse_weight;    // `pack_half4x16`; a weight of 0: no layer
    uint2 specular_roughness; // `pack_half4x16`
    uint normal;             // `oct_encode_snorm16`
    float depth;
    uint motion;             // `pack_half2x16`
    uint specular_motion;    // `pack_half2x16`
    float specular_distance;
    // Written by the view dispatch: where the camera segment through the linked medium ends,
    // m from the eye to the layer the pixel shades; 0: at the G-buffer's surface or the sky;
    // below 0: nowhere, the path carries the segment through an interior.
    float medium_end;
    // The interiors at the pixel's near-plane point.
    EyeInterior near_interior;
    // With DIELECTRIC_FROST on a pixel whose dominant layer is rough transmission: half
    // floats of the blur its lobes give the background, as a radius in pixels (low), and of
    // the transmission's `guide_luminance` (high); 0 elsewhere.
    uint frost;

    bool layered()
    {
        return (diffuse_weight.y >> 16) != 0;
    }

    // Whether the layer's depth, motions and distance replace the G-buffer's.
    bool dominant()
    {
        return unpack_half4x16(diffuse_weight).w >= 0.5;
    }

    FirstLayerGuides unpack()
    {
        float4 diffuse = unpack_half4x16(diffuse_weight);
        float4 specular = unpack_half4x16(specular_roughness);
        FirstLayerGuides l;
        l.diffuse = diffuse.rgb;
        l.weight = diffuse.a;
        l.specular = specular.rgb;
        l.roughness = specular.a;
        l.normal = oct_decode_snorm16(normal);
        l.depth = depth;
        l.motion = unpack_half2x16(motion);
        l.specular_motion = unpack_half2x16(specular_motion);
        l.specular_distance = specular_distance;
        return l;
    }

    // `l`'s diffuse albedo holds its emission, which may be past what a half holds.
    [mutating]
    void pack(FirstLayerGuides l)
    {
        diffuse_weight = pack_half4x16(float4(apply_hdr_ceiling(l.diffuse), l.weight));
        specular_roughness = pack_half4x16(float4(l.specular, l.roughness));
        normal = oct_encode_snorm16(l.normal);
        depth = l.depth;
        motion = pack_half2x16(l.motion);
        specular_motion = pack_half2x16(l.specular_motion);
        specular_distance = l.specular_distance;
    }
}

// This frame's paths look for layers in the tile, and its layer guides were written.
public static const uint TILE_TRACED = 1 << 0;
// The disc of a frosted-glass term reaches the tile (`frost_body`).
public static const uint TILE_BLURRED = 1 << 1;

// A view's layer memory at G-buffer extent `extent`, from `LayerGuide*`: a guide per pixel in
// rows of extent.x; then per LAYER_TILE tile, in rows, a word of TILE_* bits; then the indices of
// the traced ones; then their count and the workgroups of the layer guides' dispatch over them;
// then, where the view runs with DIELECTRIC_FROST, a background per pixel (`layer_backgrounds`).
public uint* layer_tile_bits(LayerGuide* layers, uint2 extent)
{
    return (uint*)(layers + extent.x * extent.y);
}

public uint* layer_tile_list(LayerGuide* layers, uint2 extent)
{
    return layer_tile_bits(layers, extent) + layer_tile_count(extent);
}

public uint* layer_tile_args(LayerGuide* layers, uint2 extent)
{
    return layer_tile_list(layers, extent) + layer_tile_count(extent);
}

// Written by the view dispatch with DIELECTRIC_FROST, on every pixel whether its tile was traced
// or not: `guide_luminance` of what the frosted-glass term blurs, the pixel's radiance or, where it
// has a blur in a tile the term reads (TILE_BLURRED), that of the path from its G-buffer surface. In
// rows of extent.x, apart from the guides, so that the term's reads share cache lines.
public float* layer_backgrounds(LayerGuide* layers, uint2 extent)
{
    return (float*)(layer_tile_args(layers, extent) + 4);
}

// `pixel`'s of `layer_backgrounds`.
public float* layer_background(PathRoot r, uint2 pixel)
{
    uint2 extent = r.gbuffer.extent;
    return layer_backgrounds(r.layers, extent) + pixel.y * extent.x + pixel.x;
}

// The pixel of invocation `lane` (row-major in its tile) of listed tile `entry`.
uint2 layer_tile_pixel(PathRoot r, uint entry, uint2 lane)
{
    uint2 extent = r.gbuffer.extent;
    uint columns = layer_tile_columns(extent);
    uint index = layer_tile_list(r.layers, extent)[entry];
    return uint2(index % columns, index / columns) * LAYER_TILE + lane;
}

// The workgroup of the dispatch over the listed tiles: half a tile.
public static const uint LAYER_GROUP_X = LAYER_TILE;
public static const uint LAYER_GROUP_Y = LAYER_TILE / 2;

// The pixel of invocation `lane` of a workgroup of the dispatch over the listed tiles,
// two workgroups to a tile; false past the list or the extent.
public bool layer_group_pixel(PathRoot r, uint3 group, uint2 lane, out uint2 pixel)
{
    uint g = grid_index(group);
    uint2 extent = r.gbuffer.extent;
    pixel = uint2(0);
    if ((g >> 1) >= layer_tile_args(r.layers, extent)[0])
        return false;
    pixel = layer_tile_pixel(r, g >> 1, lane + uint2(0, LAYER_GROUP_Y * (g & 1)));
    return all(pixel < extent);
}

// The TILE_* bits of `pixel`'s tile.
public uint pixel_tile_bits(LayerGuide* layers, uint2 extent, uint2 pixel)
{
    return layer_tile_bits(layers, extent)[layer_tile(extent, pixel)];
}

// The guide of `pixel` as this frame left it; no layer where its tile was not traced.
public LayerGuide layer_guide(LayerGuide* layers, uint2 extent, uint2 pixel)
{
    if ((pixel_tile_bits(layers, extent, pixel) & TILE_TRACED) == 0)
        return LayerGuide();
    return layers[pixel.y * extent.x + pixel.x];
}

// A path vertex: its surface, where the path came from and how rays leave it.
public struct PathVertex
{
    GSurface surface;
    float3 view;                 // unit, toward where the path came from
    // How its rays leave, under its surface's origin policy (`vertex_surface_origin`): the
    // geometric error they clear under ORIGIN_DEFAULT, or under ORIGIN_TRIANGLE and ORIGIN_STRAND
    // how far back along the geometric normal the visible triangle's or strand's plane lies, m; and
    // the coordinate scale whose rounding they clear.
    float origin_margin;
    float origin_scale;
}

// How rays leave `x`, relative to its geometric normal.
public SurfaceOrigin vertex_surface_origin(PathVertex x)
{
    uint policy = gsurface_origin(x.surface);
    SurfaceOrigin o = { policy == ORIGIN_DEFAULT ? x.origin_margin : 0.0, policy >= ORIGIN_TRIANGLE ? x.origin_margin : 0.0, x.origin_scale };
    return o;
}

// Sets `x`'s origin from `o`, which holds no more than its surface's policy keeps.
public void set_vertex_origin(inout PathVertex x, SurfaceOrigin o)
{
    x.origin_margin = o.error + o.plane;
    x.origin_scale = o.scale;
}

// Turns `x`'s geometric normal around, with its origin's plane relative to it.
public void flip_geometric_normal(inout PathVertex x)
{
    x.surface.geometric_normal = -x.surface.geometric_normal;
    if (gsurface_origin(x.surface) >= ORIGIN_TRIANGLE)
        x.origin_margin = -x.origin_margin;
}

// How far `x` lies from the eye of view `v`.
public float eye_distance(ViewConstants* v, PathVertex x)
{
    return length(x.surface.position - v.eye_render.xyz);
}

// Whether `g` is a strand that scatters as hair, where the kernel may shade one.
public bool shades_hair(GSurface g)
{
    return class_has(CLASS_HAIR) && gsurface_hair(g);
}

// The normal of the cache's cells of surface `g` (`cache_cell`): none (0) of a strand of hair, whose
// light comes from every side, so its cells are apart from those of what lies beside it.
public float3 cache_normal(GSurface g)
{
    return shades_hair(g) ? float3(0.0) : g.geometric_normal;
}

public float3 vertex_origin(PathVertex x, float3 dir)
{
    GSurface g = x.surface;
    bool strand = may2(MAY2_STRANDS) && gsurface_origin(g) == ORIGIN_STRAND;
    float radius = 0.0;
    if (strand)
        g.position -= x.origin_margin * g.geometric_normal;
    // Light leaves a strand of hair on any side. Where it goes through the strand, its ray starts on
    // the other side, across the strand along `dir`: neighbors as wide as the strand then shade as
    // much of it as they cover.
    if (shades_hair(g))
    {
        radius = length(g.strand);
        float l;
        float3 side = unit_and_length(dir - (dot(dir, g.strand) / max(radius * radius, 1e-30)) * g.strand, l);
        if (l > 1e-4)
        {
            float3 chord = max(-2.0 * dot(g.geometric_normal, side), 0.0) * side;
            g.position += radius * chord;
            g.geometric_normal += chord;
            // At a strand's end the normal points along it, and light that goes in there comes out
            // at the strand's side.
            if (dot(g.geometric_normal, dir) < 0.0)
            {
                g.position += radius * (side - g.geometric_normal);
                g.geometric_normal = side;
            }
        }
    }
    else if (strand && dot(g.geometric_normal, dir) < 0.0)
        g.geometric_normal = -g.geometric_normal;
    if (strand)
        return strand_ray_origin(g.position, g.geometric_normal, radius, x.origin_scale);
    return ray_origin(g.position, g.geometric_normal, dir, vertex_surface_origin(x));
}

// Whether a surface carries light along `wi`, with shading normal `n` and geometric normal `ng`
// whose planes both have the path on one side: `wi` lies on one side of both. Between the two
// planes the BSDF would reflect light that comes through the surface, or transmit light that
// stays on its side.
public bool sides_agree(float3 n, float3 ng, float3 wi)
{
    return dot(wi, n) * dot(wi, ng) > 0.0;
}

// `bsdf_prepare` of parameters `p` at vertex `x`.
public Bsdf vertex_bsdf(PathVertex x, BsdfParams p, float exterior_ior = 1.0, bool adjoint = false, float dispersion = 1.0)
{
    return bsdf_prepare(p, x.surface.normal, x.surface.geometric_normal, x.view, exterior_ior, adjoint, dispersion);
}

// The normal the base of vertex `x`'s BSDF `b` shades about (`IBsdf.facing`), on the side of its
// shading normal.
public float3 vertex_facing<B : IBsdf>(PathVertex x, B b)
{
    float3 n = b.facing();
    return dot(n, x.surface.normal) < 0.0 ? -n : n;
}

// Whether light passes surface `g`, or a strand of hair, by its BSDF.
public bool passes_light(GSurface g)
{
    BsdfParams p = g.bsdf;
    return shades_hair(g) || (light_passes() && (1.0 - p.metalness) * (p.transmission_weight + p.subsurface_weight) > 0.0);
}

// Whether the coat of surface `g`, which light does not pass, has a frame of its own, by which it
// may take light from below the plane its base faces.
public bool coat_apart(GSurface g)
{
    return class_has(CLASS_COAT) && may(MAY_COAT) && (g.bsdf.flags & BSDF_COAT_FRAME) != 0 && !passes_light(g);
}

// The normal vertex `x`, whose base faces `facing` (`vertex_facing`), draws its directional lights
// at (`directional_weight`): of a `coat_apart` the geometric one, which has all its light in front.
public float3 vertex_nee_normal(PathVertex x, float3 facing)
{
    return coat_apart(x.surface) ? x.surface.geometric_normal : facing;
}

// Whether vertex `x`, whose base faces `facing` (`vertex_facing`), scatters light along `wi`: where
// `sides_agree`, and off a surface that light does not pass (`passes_light`), anywhere on the
// view's side, as its coat's normal may face where its base's doesn't. The shading normal tells that
// side: it leans clear of the view's plane, and the G-buffer's rounding of the geometric normal may
// turn that one past it.
public bool scatters_along(PathVertex x, float3 facing, bool passes, float3 wi)
{
    float3 ng = x.surface.geometric_normal;
    return passes ? sides_agree(facing, ng, wi) : dot(x.view, x.surface.normal) * dot(wi, ng) > 0.0;
}

// The vertex of surface `g` reached along `dir`, its normals as `g` has them: `origin_error` is
// what its ray origin offset must cover, and its visible triangle's plane lies `depth_offset` m
// back along `dir`.
PathVertex vertex_on(ViewConstants* v, GSurface g, float origin_error, float origin_scale, float depth_offset, float3 dir)
{
    PathVertex x;
    x.surface = g;
    x.view = -dir;
    set_vertex_origin(x, surface_origin(g.position, g.position - dir * depth_offset, g.geometric_normal, gsurface_origin(g), origin_error, origin_scale));
    return x;
}

// The vertex of a resolved hit of a ray along `dir`, whose frame the hit turned toward the ray
// on a back face: the shading normal leaned toward the ray's origin where a normal map tilts it
// away, and the geometric normal facing it.
public PathVertex hit_vertex(ViewConstants* v, SurfaceHit sh, float3 dir)
{
    PathVertex x = vertex_on(v, sh.surface, sh.geometric_error, sh.origin_scale, sh.depth_offset, dir);
    // A strand's normal, which its axis lies back along, may face away at its edge.
    if (shades_hair(x.surface))
        return x;
    x.surface.normal = lean_normal(x.surface.normal, x.view);
    if (dot(x.surface.geometric_normal, x.view) < 0.0)
        flip_geometric_normal(x);
    return x;
}

// The error of the cut ray tracing holds for slot copy `copy`, in render space; 0 when the
// copy is not traced and for producer entries, which trace the clusters they raster and
// give a drawn triangle's error as its raster error.
public float traced_error(SceneRoot* s, uint copy)
{
    uint slot = copy_slot(copy);
    if (slot >= s.part_base)
        return 0.0;
    SlotStateGpu st = s.slot_state[slot];
    bool far = (copy & COPY_FAR) != 0;
    HeldRun run = held_run(s, st, RUN_FAR);
    if (far ? run.count == 0 : (st.rt_flags & RT_WRITTEN) == 0)
        return 0.0;
    // Each instance holds a cut of the model it was last written with, which the copy's step
    // may have since left.
    InstanceGpu inst = copy_record(s, copy);
    MeshGpu* mesh = s.meshes + s.models[far ? run.model : st.rt_model].mesh;
    if (mesh.rt_cut_count == 0)
        return 0.0;
    uint cut = far ? run_cut(run) : uint(st.rt_lod);
    float error = 0.0;
    if (cut != RT_CUT_BUILT)
        error = mesh.rt_cuts[cut].error;
    else if (may2(MAY2_SKINNING) && (inst.flags & INSTANCE_SKINNED) != 0)
    {
        // A skinned copy traces the BLAS its skinning built over the cut it took, as
        // `traced_row` reads it; SKIN_NO_CUT before it has taken one.
        uint k = s.skin_state[inst.pose_index].cut;
        error = mesh.skin != nullptr && k < mesh.skin.cut_count ? mesh.skin.cut_error[k] : 0.0;
    }
    else
        error = asfloat(s.cut.slots[slot_cut(s, slot).owner].rt_error);
    Placement pl;
    if (!copy_placement(s, copy, inst, false, s.origin_cell.xyz, float3(0.0), uint(s.origin_cell.w), pl))
        return 0.0;
    return error * pl.scale;
}

// Alpha-tested candidates through the linked surface's coverage.
public struct Alpha<S : ISurfaces> : IAnyHit
{
    SceneRoot* scene;
    ViewConstants* view;
    float3 dir;
    HitContext context;

    bool accept(Candidate c)
    {
        return c.cluster_id >= 0 && cover_decision<S>(scene, view, COVER_ALPHA, PRESENCE_NONE, 0, context, dir, c.class_id, c.instance_index, uint(c.cluster_id), c.primitive_index, c.barycentrics);
    }
}

// Most candidates a ray that resolves particles and light proxies visits.
public static const uint PARTICLE_CANDIDATES = 64;

// Lights a ray tracked past an ideal surface meets whose light an estimate owns, listed in
// the first three of a path's manifold words, nearest first: the walks' stage decides a ray's
// lights in rounds of as many owned ones.
public static const uint MANIFOLD_OWNED = 12;

// What a BSDF ray meets in front of its hit, as `trace_resolve_translucent` layers it: each
// particle is a layer of its emission at its opacity, and each sphere or rect light's proxy a
// layer that only emits, unexposed. Emission is weighed by the balance heuristic against the
// light set's sampling where `pdf` (the ray's density, 0 for none) is above 0; densities take
// the distance and direction from the vertex at `from`. A particle lights its front, and its
// back where it is double-sided or has a back of its own, as light sampling takes it. What
// light sampling draws keeps `own` of its emission; `adds` is false where the ray adds none.
public struct PathEmission<S : ISurfaces> : ITranslucent
{
    SceneRoot* scene;
    LightSetGpu* set;
    LocalLights* local;
    float3 origin;           // the ray's
    float3 dir;
    float3 from;             // the vertex's position
    float3 normal;           // the vertex's shading normal, zero in a medium
    float pdf;
    float run;               // the vertex's next-event probability
    float t_max;             // the ray's hit, or infinity
    float3 own;
    bool adds;
    // The ray crossed the surfaces of solid glass since its vertex scattered (`PDF_TRACKED`): the
    // sphere and rect lights past them are the walks' and, past a last surface that is not ideal
    // (`pdf` above 0), the jobs of that surface's vertex; past an ideal one, the ray's where no
    // estimate owns them, of those it meets from `lo` to before `hi` m along it, which the walks'
    // stage decided and whose owned ids, MANIFOLD_OWNED at most, `owned` lists
    // (`path_manifold_walk`). Where `lights_only`, it takes those lights' light alone, through
    // what lies in front of them.
    bool tracked;
    uint4* owned;
    float lo;
    float hi;
    bool lights_only;

    private bool owns(uint id)
    {
        bool found = false;
        for (uint k = 0; k < MANIFOLD_OWNED / 4; k++)
            found = found || any(load_coherent(owned + k) == id);
        return found;
    }

    float4 layer(inout Candidate c)
    {
        if (may(MAY_PARTICLES) && may2(MAY2_POINTS) && !c.triangle && c.class_id == CLASS_PARTICLE)
            return point_layer(c);
        if (!c.triangle)
        {
            float3 l;
            float t;
            uint id = c.instance_index - scene.light_base;
            if (!adds || c.class_id != CLASS_LIGHT || id >= scene.light_capacity || !light_proxy_hit(set, id, origin, dir, t_max, t, l) || !any(l > 0.0))
                return float4(0.0);
            if (tracked && (pdf > 0.0 || t < lo || !(t < hi) || owns(id)))
                return float4(0.0);
            c.t = t;
            float w = 1.0;
            if (pdf > 0.0)
            {
                float3 toward = normalize(origin + dir * t - from);
                w = mis_balance(pdf, run * nee_local_light_pdf(set, local, normal, id, from, toward));
            }
            return float4(l * own * w, 0.0);
        }
        uint material;
        float3 n;
        float3 e;
        float a;
        if (c.class_id != CLASS_PARTICLE || c.cluster_id < 0
            || !resolve_particle<S>(scene, c.instance_index, uint(c.cluster_id), c.primitive_index, c.barycentrics, dir, material, n, e, a))
            return float4(0.0);
        a = saturate(a);
        uint flags = scene.materials[material].flags;
        bool back = dot(n, dir) >= 0.0;
        if (!adds || lights_only || (back && (flags & (MATERIAL_DOUBLE_SIDED | MATERIAL_HAS_BACK)) == 0))
            return float4(0.0, 0.0, 0.0, a);
        float3 w = float3(1.0);
        if ((pdf > 0.0 || any(own != 1.0)) && any(e > 0.0))
        {
            EmitterHit h = emitter_hit(set, c.instance_index, uint(c.cluster_id), c.primitive_index, c.barycentrics, back && (flags & MATERIAL_HAS_BACK) != 0);
            if (h.density > 0.0)
            {
                w = own;
                if (pdf > 0.0)
                {
                    float3 v = h.point - from;
                    float distance = length(v);
                    float cos_light = distance > 0.0 ? dot(h.normal, v / distance) : 0.0;
                    w *= mis_balance(pdf, run * nee_emissive_pdf(set, local, normal, h, distance, cos_light));
                }
            }
        }
        return float4(e * (a * w), a);
    }

    // A point the ray meets before its hit, and not around it (`point_box`), as shadow rays meet
    // it: a layer of its emission at its opacity, at the ray's nearest approach to its center,
    // which lights every side alike.
    private float4 point_layer(inout Candidate c)
    {
        uint entry;
        float t;
        float2 q;
        if (!point_box(scene, c.instance_index, c.primitive_index, origin, dir, t_max, false, entry, t, q))
            return float4(0.0);
        c.t = t;
        float a = point_opacity(scene, entry, c.primitive_index, q);
        if (!adds || lights_only)
            return float4(0.0, 0.0, 0.0, a);
        float3 e = point_emission<S>(scene, entry, c.primitive_index, q);
        float3 w = float3(1.0);
        if ((pdf > 0.0 || any(own != 1.0)) && any(e > 0.0))
        {
            EmitterHit h = point_emitter_hit(set, entry, c.primitive_index, from, dir);
            if (h.density > 0.0)
            {
                w = own;
                // Light sampling's shadow rays stop at solid glass, so past it the ray's is the
                // only estimate of the point's light.
                if (pdf > 0.0 && !tracked)
                    w *= mis_balance(pdf, run * nee_emissive_pdf(set, local, normal, h, distance(h.point, from), -1.0));
            }
        }
        return float4(e * (a * w), a);
    }

    bool accept(Candidate c)
    {
        return false;
    }
}

public RayDesc path_ray(float3 origin, float3 dir, float t_max)
{
    RayDesc r;
    r.Origin = origin;
    r.Direction = dir;
    r.TMin = 0.0;
    r.TMax = t_max;
    return r;
}

// Probability that a vertex runs next-event estimation: 1 unless it is a smooth metal or
// transmitting dielectric without directional light, which runs it with probability roughness
// / `NEE_METAL_ROUGHNESS` in the share of its light that such lobes carry.
float nee_probability(LightSetGpu* set, GSurface s)
{
    return nee_probability(set, s, s.normal);
}

// As above, for a vertex that draws its directional lights at `normal`: zero for none.
public float nee_probability(LightSetGpu* set, GSurface s, float3 normal)
{
    float total;
    if (directional_share(set, normal, total) > 0.0)
        return 1.0;
    BsdfParams p = s.bsdf;
    float specular = p.metalness + (1.0 - p.metalness) * p.transmission_weight;
    return lerp(1.0, saturate(p.specular_roughness / NEE_METAL_ROUGHNESS), specular);
}

// The local light sampler `pixel` reads (`tile_local_lights`), or null.
public LocalLights* pixel_local_lights(PathRoot r, uint2 pixel)
{
    return tile_local_lights(r.local, r.local_columns, r.frame, r.seed, pixel, r.gbuffer.extent);
}

// What next-event estimation weighs light by at a vertex: a surface's BSDF or a medium's
// phase function.
interface IScatter
{
    // BSDF x cos, or the phase function, toward `wi`; in `pdf` the density the vertex's own
    // sampling draws `wi` with, and in `diffuse` what of the value its diffuse lobes give.
    float3 eval_and_pdf(float3 wi, out float pdf, out float3 diffuse);
    // Whether `eval_and_pdf` gives 0 toward every direction.
    bool specular_only();
}

// The bounces after which a path ends, and those after which one ends at a strand of hair or a
// surface that a ray off one meets.
public uint max_bounces(PathRoot r)
{
    return r.bounces & 0xFFFF;
}

public uint strand_bounces(PathRoot r)
{
    return r.bounces >> 16;
}

// Light candidates a path's first vertex draws, and each later vertex.
public uint primary_candidates(PathRoot r)
{
    return r.candidates & 0xFFFF;
}

public uint bounce_candidates(PathRoot r)
{
    return r.candidates >> 16;
}

// Whether the root is the accumulation reference.
public bool path_reference(PathRoot r)
{
    return may(MAY_REFERENCE) && (r.dielectric_flags & DIELECTRIC_REFERENCE) != 0;
}

// Whether the photons of `g` land in the reference's photon map and not in the real-time grid.
public bool maps_photons(CausticsGpu* g)
{
    return may(MAY_REFERENCE) && g.mode == CAUSTICS_MAP;
}

// Whether the root's paths fly their rays outside every interior through the linked medium: the
// reference's, where the kernels link one.
public bool path_flies(PathRoot r)
{
    return may(MAY_MEDIUM) && path_reference(r) && (r.dielectric_flags & DIELECTRIC_LINKED_MEDIUM) != 0;
}

// Whether a vertex on `s` at path depth `depth` walks its subsurface share, on a path that
// `walked` already, with a ray cone `cone_width` m wide there. The reference walks every one.
public bool may_walk(PathRoot r, GSurface s, uint depth, bool walked, float cone_width)
{
    return walks_at(r.dielectric_flags, r.sss_flags, r.subsurface_table, s, depth, walked, cone_width);
}

// `may_walk` of a root with these `PathRoot` fields.
public bool walks_at(uint dielectric_flags, uint sss_flags, SubsurfaceTableGpu* table, GSurface s, uint depth, bool walked, float cone_width)
{
    BsdfParams p = s.bsdf;
    if (!(p.subsurface_weight > 0.0) || (p.flags & BSDF_THIN_WALLED) != 0)
        return false;
    if ((dielectric_flags & DIELECTRIC_REFERENCE) != 0)
        return true;
    if (((sss_flags & SSS_PRIMARY_ONLY) != 0 && depth != 0) || ((sss_flags & SSS_FIRST_ONLY) != 0 && walked))
        return false;
    // Light carried through the volume spreads over its diffusion length, 1 / (sigma sqrt(3 (1 - a)
    // (1 - g a))), and at least a mean free path where it is absorbed sooner.
    SubsurfaceVolume v = walk_volume(table, p);
    float3 a = saturate(v.albedo);
    float3 decay = v.extinction * min(sqrt(3.0 * (1.0 - a) * (1.0 - v.anisotropy * a)), 1.0);
    return WALK_FOOTPRINT * cone_width * min(decay.x, min(decay.y, decay.z)) <= 1.0;
}

// The parameters a vertex shades with: its subsurface share as diffuse reflection unless it
// `walks`.
public BsdfParams walk_params(BsdfParams p, bool walks)
{
    return walks ? p : bsdf_subsurface_diffuse(p);
}

// Whether a stage's opaque vertices may walk: its BSDF holds the subsurface lobe, which its
// surfaces walk where the scene may.
public bool path_walks(bool layer)
{
    return !layer && class_has(CLASS_SUBSURFACE) && may(MAY_WALK);
}

// The BSDF of the strand of hair `x`.
public HairBsdf strand_bsdf(SceneRoot* s, PathVertex x)
{
    GSurface g = x.surface;
    return hair_prepare(s.materials[g.material].hair, g.bsdf.base_color, g.normal, normalize(g.strand), x.view);
}

// In `b` the BSDF of a view's first path vertex `x` on the G-buffer outside every interior, as
// `path_vertex` prepares it, for the passes that draw its first light ahead of the path, of a
// root with these `PathRoot` fields; `x` takes the walk's parameters (`walk_params`). False where
// the path takes no light drawn ahead there: the vertex takes none (GBUFFER_UNLIT), its BSDF draws
// by delta lobes alone, or it is a strand of hair, which shares little of its light with the
// pixels beside it.
public bool first_vertex_bsdf(uint dielectric_flags, uint sss_flags, SubsurfaceTableGpu* table, ViewConstants* view, inout PathVertex x, out Bsdf b)
{
    bool walks = false;
    if (path_walks(false))
    {
        float width = cone_width(camera_cone(view), eye_distance(view, x));
        walks = walks_at(dielectric_flags, sss_flags, table, x.surface, 0, false, width);
        x.surface.bsdf = walk_params(x.surface.bsdf, walks);
    }
    b = vertex_bsdf(x, x.surface.bsdf);
    b.walk_apart = walks;
    return (x.surface.flags & GBUFFER_UNLIT) == 0 && !b.specular_only() && !shades_hair(x.surface);
}

// A sampler of a walk's own, keyed on one dimension of `rng`.
Sampler walk_sampler(inout Sampler rng)
{
    Sampler walk = rng;
    walk.seed = pcg(hash_combine(rng.seed, rng.dimension) ^ WALK_STREAM);
    walk.dimension = 0;
    rng.next();
    return walk;
}

// A walk's exit: Lambert reflection on the exit's shading normal `n`, times the share of
// the subsurface material `p` that leaves toward each direction (`bsdf_walk_exit`).
public struct WalkExitScatter : IScatter
{
    BsdfParams p;
    float3 n;

    float3 eval(float3 wi)
    {
        float c = dot(n, wi);
        if (!(c > 0.0))
            return float3(0.0);
        return bsdf_walk_exit(p, n, wi) * (c * INV_PI);
    }

    float pdf(float3 wi)
    {
        return cosine_hemisphere_pdf(dot(n, wi));
    }

    float3 eval_and_pdf(float3 wi, out float density, out float3 diffuse)
    {
        density = pdf(wi);
        diffuse = eval(wi);
        return diffuse;
    }

    bool specular_only()
    {
        return false;
    }
}

// The subsurface walk of vertex `x` (parameters `p`) entered along `wi`, through the medium of
// `walk_volume`, from inside the traced surface, past the raster's error and float32 rounding at
// `x`'s magnitude and coordinate scale, where its first query starts; its steps count from the
// surface (`exit_vertex_of`, `run_walk`). It draws from a sampler of its own, keyed on one
// dimension of `rng`.
public Walk walk_from(PathRoot r, PathVertex x, BsdfParams p, float3 wi, inout Sampler rng)
{
    GSurface g = x.surface;
    float3 origin = vertex_origin(x, -g.geometric_normal);
    return walk_start(origin, wi, walk_volume(r.subsurface_table, p), 1.0, walk_sampler(rng));
}

// The exit scatter of a walk leaving at `x` with parameters `p`.
public WalkExitScatter walk_exit(PathVertex x, BsdfParams p)
{
    WalkExitScatter f = { p, x.surface.normal };
    return f;
}

public bool is_layer(Hit h)
{
    return may(MAY_LAYERS) && h.hit && (h.class_id == CLASS_DIELECTRIC || h.class_id == CLASS_PRESENCE);
}

// Light from outside as an interior's walk gathers it where it leaves through a surface of
// `eta` times the outside's IOR. The radiance inside is taken as uniform, so what leaves along
// the walk's way out arrives from `wi` by Lambert reflection on outward normal `n` times the
// Fresnel transmission from `wi`, over its mean, which keeps the energy of uniform light.
public struct InteriorExitScatter : IScatter
{
    float3 n;
    float eta;
    float scale;             // 1 / the transmission's cosine-weighted mean

    // The share of light the surface lets in at cosine `c` outside.
    float transmission(float c)
    {
        return 1.0 - openpbr_fresnel(eta, c);
    }

    float3 eval(float3 wi)
    {
        float c = dot(n, wi);
        if (!(c > 0.0))
            return float3(0.0);
        return float3(transmission(c) * scale * c * INV_PI);
    }

    float pdf(float3 wi)
    {
        return cosine_hemisphere_pdf(dot(n, wi));
    }

    // The lobe seen from inside, at cosine `c` to the normal of the way out: the Fresnel
    // transmission out times the cosine, over its integral over the hemisphere inside, which is
    // the outside's over the IOR squared.
    float inside(float c)
    {
        return (1.0 - openpbr_fresnel(1.0 / eta, c)) * c * eta * eta * scale * INV_PI;
    }

    // `inside` along unit `way` from inside, 0 where its refraction out lies behind the plane of
    // outward normal `plane`.
    float leaves(float3 way, float3 plane)
    {
        float c = dot(way, n);
        // Past the critical angle the refraction is 0.
        if (!(c > 0.0) || !(dot(refract(way, -n, eta), plane) > 0.0))
            return 0.0;
        return inside(c);
    }

    float3 eval_and_pdf(float3 wi, out float density, out float3 diffuse)
    {
        density = pdf(wi);
        diffuse = eval(wi);
        return diffuse;
    }

    bool specular_only()
    {
        return false;
    }
}

public InteriorExitScatter interior_exit(float3 n, float eta)
{
    InteriorExitScatter f = { n, eta, 1.0 };
    // The mean, evenly in the cosine squared.
    float sum = 0.0;
    for (uint i = 0; i < 16; i++)
        sum += f.transmission(sqrt((float(i) + 0.5) / 16.0));
    f.scale = 16.0 / sum;
    return f;
}
// `LayerVertex.kind`.
static const uint VERTEX_OPAQUE = 0;
static const uint VERTEX_LAYER = 1;

// A vertex of a path.
public struct LayerVertex
{
    PathVertex x;            // a layer's normals keep the material's orientation
    uint kind;               // VERTEX_*
    uint section;            // a layer's section material, which owns its interior
    bool front;              // a layer reached from its front side
    float anisotropy;        // a scatter's phase function
}

// The layer vertex of surface `g` of section material `section`, as `vertex_on` places it, reached
// from its front side where `front` holds: the shading normal leaned toward the ray's origin on
// that side, both normals kept on the material's front side so the BSDF sees which side the path
// is on.
LayerVertex layer_on(ViewConstants* v, GSurface g, float origin_error, float origin_scale, float depth_offset, float3 dir, uint section, bool front)
{
    LayerVertex l;
    l.kind = VERTEX_LAYER;
    l.section = section;
    l.front = front;
    l.anisotropy = 0.0;
    l.x = vertex_on(v, g, origin_error, origin_scale, depth_offset, dir);
    float side = front ? 1.0 : -1.0;
    l.x.surface.normal = side * lean_normal(side * g.normal, l.x.view);
    return l;
}

// The vertex of a layer hit by a ray along `dir`, as `layer_on` makes it.
public LayerVertex layer_vertex(ViewConstants* v, SurfaceHit sh, float3 dir)
{
    return layer_on(v, sh.surface, sh.geometric_error, sh.origin_scale, sh.depth_offset, dir, sh.section, dot(sh.surface.geometric_normal, dir) < 0.0);
}

public LayerVertex opaque_vertex(PathVertex x)
{
    LayerVertex l;
    l.x = x;
    l.kind = VERTEX_OPAQUE;
    l.section = MATERIAL_NONE;
    l.front = true;
    l.anisotropy = 0.0;
    return l;
}

public bool thin_walled(GSurface s)
{
    return (s.bsdf.flags & BSDF_THIN_WALLED) != 0;
}

// Whether a vertex on `g`, `inside` an interior or not, draws its directional lights with no
// normal because its BSDF may pass light diffusely through a thin wall, or scatters it to every
// side of a strand of hair: a light behind lights it as one in front does. With its normal, a light
// behind would get no weight (`directional_weight`) and reach the vertex only where a BSDF ray
// meets the light's disc. Inside an interior a walk may bend a directional light toward either
// side, as `any_side_nee` says.
public bool two_sided_nee(GSurface g, bool inside)
{
    if (shades_hair(g))
        return true;
    BsdfParams p = g.bsdf;
    return may(MAY_SUBSURFACE) && class_has(CLASS_SUBSURFACE | CLASS_THIN) && !inside && thin_walled(g)
        && (1.0 - p.metalness) * (1.0 - p.transmission_weight) * p.subsurface_weight > 0.0;
}

// The parameters of layer or opaque vertex `l`, its coat, fuzz and film collapsed with `collapse`.
public BsdfParams vertex_params(LayerVertex l, bool collapse)
{
    return collapse ? bsdf_collapse(l.x.surface.bsdf) : l.x.surface.bsdf;
}

float2 dispersion_factors(SceneRoot* s, uint m, float4 point)
{
    if (m == MATERIAL_NONE)
        return float2(0.0);
    return material_dispersion(s.materials + m, point);
}

// All wavelengths read the same two media at the same entry points.
public struct LayerDispersion
{
    float2 material;
    float2 outside;
    float exterior;

    // `bsdf_prepare`'s `dispersion` at `nm`.
    public float factor(float nm)
    {
        return dispersion_factor(material.x, material.y, nm);
    }

    public float exterior_ior(float nm)
    {
        return dispersed_ior(exterior, outside.x, outside.y, nm);
    }
}

// Whether layer vertex `l`, reached with `interior`, has a dispersive side.
public bool layer_disperses(SceneRoot* s, LayerVertex l, Interior interior)
{
    uint m = l.section;
    return l.kind == VERTEX_LAYER && (disperses(s, m) || disperses(s, interior.outside(m, m)));
}

// The BSDF of layer or opaque vertex `l`, against the interior list the path arrived with: a
// layer's exterior IOR is the innermost other entry's, an opaque vertex's the innermost entry's,
// so a pool floor meets water. Unless the vertex `walks`, its subsurface share is diffuse
// reflection. A layer takes both IORs at wavelength `nm` where it is above 0, else at 587.6 nm.
public Bsdf prepare_vertex(SceneRoot* s, LayerVertex l, Interior interior, bool collapse, bool walks, bool adjoint, float nm, out LayerDispersion dispersion)
{
    dispersion = {};
    BsdfParams p = walk_params(vertex_params(l, collapse), walks);
    uint m = l.section;
    bool layer = l.kind == VERTEX_LAYER;
    uint outside = layer ? interior.outside(m, m) : interior.innermost();
    float exterior = interior_ior(s, outside);
    float factor = 1.0;
    // The specializer folds a branch on the mask, not a wavelength that is 0 without dispersion.
    if (may(MAY_DISPERSION) && layer && nm > 0.0)
    {
        // A path inside `m` read it where it entered; a path meeting it reads it here.
        float4 entered = interior.point(m);
        float4 point = entered.x != NO_MEDIUM_POINT.x ? entered : l.x.surface.medium_point;
        dispersion.material = dispersion_factors(s, m, point);
        dispersion.outside = dispersion_factors(s, outside, interior.point(outside));
        dispersion.exterior = exterior;
        factor = dispersion.factor(nm);
        exterior = dispersion.exterior_ior(nm);
    }
    return vertex_bsdf(l.x, p, exterior, adjoint, factor);
}

public Bsdf prepare_vertex(SceneRoot* s, LayerVertex l, Interior interior, bool collapse, bool walks, bool adjoint, float nm)
{
    LayerDispersion dispersion;
    return prepare_vertex(s, l, interior, collapse, walks, adjoint, nm, dispersion);
}

// The hero wavelength's sample of pixel `pixel`, a dimension of its own.
public float wavelength_sample(PathRoot r, uint2 pixel)
{
    Sampler rng = Sampler(pixel, r.frame, r.seed ^ LAYER_STREAM ^ WAVELENGTH_STREAM);
    return rng.next();
}

// The incident radiance the last point of a path in an interior, or at a layer past its dielectric
// depth, takes from the world cache at `p`: that of the cell of the interior of material `medium`
// there, or the mean of the surface cells facing along and against `dir` where none holds any,
// the point lies in no interior (MATERIAL_NONE) or the view asks for no bounces, as its froxels
// take none of a medium's cells then. Draws twelve sampler dimensions.
public float3 interior_ambient(PathRoot r, float3 p, uint medium, float3 dir, inout Sampler rng)
{
    float3 sum = float3(0.0);
    float4 u = rng.next4();
    if (may(MAY_SCATTERING) && medium != MATERIAL_NONE && max_bounces(r) > 0)
    {
        CacheCell cell = cache_medium_cell(r.cache, r.scene, p, medium, u, true);
        if (cache_read_medium(r.cache, r.scene, cell.key, cell.carry, true, sum))
            return sum;
        sum = float3(0.0);
    }
    for (uint k = 0; k < 2; k++)
    {
        float3 n = k == 0 ? dir : -dir;
        CacheCell cell = cache_cell(r.cache, r.scene, p, n, rng.next4().xyz, true);
        float3 cached;
        if (cache_lookup(r.cache, r.scene, cell, p, n, rng, cached))
            sum += cached;
    }
    return 0.5 * sum;
}

// The roughness from which an interior's real-time walk takes the light through its rough
// surface wherever it meets it, as the reference does. Below it, a step from a scatter lets light
// in only where it leaves, by that scatter through the surface's plane, which is quieter where
// the surface's transmission from inside is narrow and biased on bodies that curve within a few
// mean free paths.
public static const float INTERIOR_EXACT_ROUGHNESS = 0.6;

// Where a walk that a surface at `p` of outward geometric normal `normal` and origin `o` reflected
// back inside goes on from: past the rounding alone, from the visible triangle's plane, so its next
// step traces the geometry the surface came from, and its medium reaches the surface.
public float3 walk_reflected_origin(float3 p, float3 normal, SurfaceOrigin o)
{
    o.error = 0.0;
    return ray_origin(p, normal, -normal, o);
}

// The walk of interior medium `im` from a scatter at `from` reached along `dir`, its surface
// `ior` times the outside's.
public Walk walk_interior(float3 from, float3 dir, InteriorMedium im, float ior, inout Sampler rng)
{
    SubsurfaceVolume volume;
    volume.extinction = im.sigma_t;
    volume.albedo = im.albedo();
    volume.anisotropy = im.anisotropy;
    Sampler walk = walk_sampler(rng);
    float2 u = walk.next2();
    return walk_start(from, sample_hg(im.anisotropy, dir, u), volume, ior, walk);
}

// An update path: it resamples the cache from its second opaque vertex on, where its ray reached
// past CACHE_MIN_RAY_CELLS voxels as a view path's must, and adds to the cell of each of its first
// `UPDATE_VERTICES` opaque vertices the light that vertex scattered, over its albedo, and to those of
// its scatters in a medium the light that reached them.
public struct CacheUpdate
{
    uint count;
    private uint2 keys[UPDATE_VERTICES];
    private uint albedo[UPDATE_VERTICES];   // the albedo, as `pack_rgb9e5`
    private uint carry[UPDATE_VERTICES];    // the cell's `CacheCell.carry`, for the cells above it
    float3 scale[UPDATE_VERTICES];      // 1 / (throughput x albedo) per channel, 0 where the albedo is
    float3 before[UPDATE_VERTICES];     // the path's radiance on arrival
    // What the sample of the vertex that feeds a cell of `cache_deep_normal` weighs there, in parts of
    // CACHE_SAMPLE_PARTS, 0 until one does. View paths weigh the cell's light by their throughput
    // times the strand's albedo, so its mean does too. That is about the albedo squared where a path
    // came straight off a strand like it, which this divides by, so that cells in dark hair settle
    // after as many samples as others.
    private uint deep_parts;
    // Of the vertices that are scatters in a medium (`scatters`), the path's radiance at arrival and
    // what it gathered since that the froxels take themselves: the lights' along the straight way or
    // the chain an estimate's own walk finds. Whether the path has `gone` on from its last vertex, to
    // the next, the environment or a cell, as before its first.
    private float3 direct[UPDATE_VERTICES];
    private uint scatters;
    private bool gone;

    __init()
    {
        count = 0;
        deep_parts = 0;
        scatters = 0;
        gone = true;
        for (uint i = 0; i < UPDATE_VERTICES; i++)
        {
            keys[i] = 0;
            albedo[i] = 0;
            carry[i] = 0;
            scale[i] = float3(0.0);
            before[i] = float3(0.0);
            direct[i] = float3(0.0);
        }
    }

    // The path reached a vertex at `position` with geometric normal `normal` whose albedo, as the
    // cache holds light by it, times the path's throughput is `weight`, the albedo itself
    // `albedo` (`pack_rgb9e5`), with `radiance` gathered, and drew `u` for it: whether it adds to
    // a cell for the vertex, and that cell's key and `CacheCell.carry` in `fed`. A scatter's
    // `medium` is its interior's material, MATERIAL_NONE at a surface.
    [mutating]
    bool vertex(PathRoot r, float3 weight, uint albedo, float3 position, float3 normal, float3 radiance, float u, uint medium, out uint3 fed)
    {
        fed = uint3(0);
        reached(radiance);
        if (count >= UPDATE_VERTICES || !any(weight > 1e-6))
            return false;
        // View paths end at the first strand they meet off another, so only that one feeds deep cells.
        if (cache_deep(normal))
        {
            if (deep_parts != 0)
                normal = float3(0.0);
            else
            {
                float own = max_component(unpack_rgb9e5(albedo));
                float share = min(max_component(weight) / max(own * own, 1e-6), 16.0);
                deep_parts = uint(ceil(share * float(CACHE_SAMPLE_PARTS)));
            }
        }
        CacheCell cell;
        if (may(MAY_SCATTERING) && medium != MATERIAL_NONE)
        {
            cell = cache_medium_cell(r.cache, r.scene, position, medium, float4(float3(0.5), u), false);
            scatters |= 1u << count;
        }
        else
            cell = cache_cell(r.cache, r.scene, position, normal, float3(0.5, 0.5, u), false);
        gone = false;
        fed = uint3(cell.key, cell.carry);
        keys[count] = cell.key;
        carry[count] = cell.carry;
        this.albedo[count] = albedo;
        scale[count] = select(weight > 1e-6, 1.0 / weight, float3(0.0));
        before[count] = radiance;
        count++;
        return true;
    }

    // The seeded walks of the last vertex's job brought the path `radiance`.
    [mutating]
    void strayed(float3 radiance)
    {
        if (!gone)
            direct[count - 1] -= radiance;
    }

    // The path reached a vertex, the environment, or its end in a cell, with `radiance` gathered.
    [mutating]
    void reached(float3 radiance)
    {
        if (!may(MAY_SCATTERING) || gone)
            return;
        gone = true;
        direct[count - 1] += radiance;
    }

    // The path ended with `radiance`.
    [mutating]
    void finish(PathRoot r, float3 radiance)
    {
        reached(radiance);
        for (uint i = 0; i < count; i++)
        {
            float3 sample = (radiance - before[i]) * scale[i];
            bool in_medium = may(MAY_SCATTERING) && (scatters & (1u << i)) != 0;
            // A medium's light is the same from every side it is seen from.
            bool fills = i == 0 && !in_medium;
            cache_add_up(r.cache, r.scene, keys[i], carry[i], r.frame, sample, unpack_rgb9e5(albedo[i]), fills, cache_deep_key(keys[i]) ? deep_parts : CACHE_SAMPLE_PARTS);
            if (in_medium)
            {
                float3 indirect = (radiance - direct[i]) * scale[i];
                cache_add_up(r.cache, r.scene, cache_medium_indirect_key(keys[i]), carry[i], r.frame, indirect, float3(1.0), false);
            }
        }
    }
}

// The albedo a photon's deposit at a surface prepared as `b` takes: its diffuse and subsurface
// lobes'.
public float3 photon_albedo<B : IBsdf>(B b)
{
    return b.diffuse_reflection() + b.diffuse_transmission() + b.albedo().subsurface;
}

// How a path starts: the interiors around it and the camera ray its first iteration traces.
public struct PathStart
{
    float3 origin;
    float3 dir;
    float t_max;             // m along `dir`
    float offset;            // m from the eye to `origin`
    float axis;              // cosine between `dir` and the view axis
    uint mask;               // the ray's, with `gbuffer`; 0: no ray, which starts the path at the G-buffer's surface
    bool gbuffer;            // the ray only looks for layers before the G-buffer's surface
    Interior interior;
    float3 throughput;       // what the path carries from its start
}

// The first vertex of `pixel` from the G-buffer; false for sky pixels.
public bool gbuffer_vertex(SceneRoot* s, ViewConstants* v, GBufferGpu* gbuffer, uint2 pixel, out PathVertex x)
{
    x = PathVertex();
    GSurface g = load_gsurface(s, v, gbuffer, pixel);
    if (g.material == MATERIAL_NONE)
        return false;
    x.surface = g;
    float3 to_eye = v.eye_render.xyz - g.position;
    float distance = length(to_eye);
    x.view = to_eye / max(distance, 1e-30);
    // A camera ray's hit lies on the geometry that a path's other rays trace.
    float error = gbuffer.traced != 0 ? g.raster_error : max(g.raster_error, traced_error(s, g.instance));
    // The position comes from the depth target, so it rounds at the eye's distance too.
    uint word = gbuffer.origins[pixel.y * gbuffer.extent.x + pixel.x];
    float scale = max(distance, origin_word_scale(word));
    set_vertex_origin(x, surface_origin(g.position, g.position + x.view * origin_word_offset(word), g.geometric_normal, gsurface_origin(g), error, scale));
    return true;
}

// A thin lens's camera ray of `pixel`: from a point of the aperture disc of radius `aperture` m
// through a jittered point of the pixel on the focal plane `focus` m along the view axis, starting
// `from` m along that axis. A pinhole's, of no aperture, passes through the pixel's center, which
// the view's jittered projection puts on the point the raster samples. Draws four sampler
// dimensions.
public PathStart lens_start(PathRoot r, uint2 pixel, float aperture, float focus, float from, inout Sampler rng)
{
    ViewConstants* v = r.view;
    float2 in_pixel = rng.next2();
    float2 uv = (float2(pixel) + (aperture > 0.0 ? in_pixel : float2(0.5))) / float2(v.extent);
    float3 through = view_direction(v, uv);
    float3 at_focus = through * (focus / max(-through.z, 1e-6));
    float3 lens = float3(sample_disk_concentric(rng.next2()) * aperture, 0.0);
    float3 view_dir = normalize(at_focus - lens);
    PathStart start = PathStart();
    start.offset = from / max(-view_dir.z, 1e-6);
    start.origin = render_from_view(v, lens + view_dir * start.offset);
    start.dir = render_direction(v, view_dir);
    start.t_max = positive_infinity();
    start.axis = -view_dir.z;
    start.interior = Interior();
    start.throughput = float3(1.0);
    return start;
}

// The interiors at `origin`, a point of the lens: `camera_medium`, flipped at each surface between
// the eye and it.
public Interior lens_interior<S : ISurfaces>(PathRoot r, float3 origin)
{
    ViewConstants* v = r.view;
    Interior interior = Interior();
    if (r.camera_medium != MATERIAL_NONE)
        interior.cross(r.scene, r.camera_medium, true);
    float3 eye = v.eye_render.xyz;
    float t = length(origin - eye);
    surface_crossings<S>(r.scene, v, eye, (origin - eye) / t, t, interior);
    return interior;
}

// The camera ray of `pixel` of view `v` from the near plane: toward the G-buffer `gb`'s
// surface, where the tile may hold a layer before it. It takes layers alone, since the G-buffer
// holds the opaque surface the camera sees; a model that mixes classes holds opaque geometry its
// mask can't turn away, which a search goes on past.
public PathStart pinhole_start(ViewConstants* v, GBufferGpu* gb, uint2 pixel, bool traced)
{
    float2 uv = (float2(pixel) + 0.5) / float2(v.extent);
    PathStart start = PathStart();
    start.dir = render_direction(v, view_direction(v, uv));
    start.origin = render_from_view(v, view_position(v, uv, 1.0));
    start.offset = length(start.origin - v.eye_render.xyz);
    float depth = gb.depth.get<Texture2D<float>>().Load(int3(pixel, 0));
    start.t_max = depth > 0.0 ? max((length(view_position(v, uv, depth)) - start.offset) * (1.0 - 1e-5), 0.0) : positive_infinity();
    start.axis = 1.0;
    start.mask = traced ? MASK_DIELECTRIC : 0;
    start.gbuffer = true;
    start.interior = Interior();
    start.throughput = float3(1.0);
    return start;
}

// The interiors around `pixel`'s G-buffer surface, which its `pinhole_start` ray `start`
// reaches, from this frame's layer memory `layers` (null for none): on a tile the layer
// guides traced, those at its near-plane point flipped at each surface the ray crosses before
// it; elsewhere none, since no layer lies before the surface and the eye lies in no medium.
public Interior gbuffer_interior<S : ISurfaces>(SceneRoot* s, ViewConstants* v, LayerGuide* layers, uint2 extent, uint2 pixel, PathStart start)
{
    if (layers == nullptr || (pixel_tile_bits(layers, extent, pixel) & TILE_TRACED) == 0)
        return Interior();
    Interior interior = Interior(layers[pixel.y * extent.x + pixel.x].near_interior);
    if (isfinite(start.t_max))
        surface_crossings<S>(s, v, start.origin, start.dir, start.t_max, interior);
    return interior;
}

// Whether `pixel`'s path runs this frame, with probability `PathRoot.pixel_fraction`.
public bool runs_path(PathRoot r, uint2 pixel)
{
    Sampler subset = Sampler(pixel, r.frame, r.seed ^ SUBSET_STREAM);
    return r.pixel_fraction >= 1.0 || subset.next() < r.pixel_fraction;
}

// Whether `pixel` is the root's launch's, of the pixels it runs over: where a view has full paths,
// their own launch (LIGHT_FULL_PATHS) runs over their pixels alone and the view's leaves them to it.
// The two may run side by side, so neither may write a pixel of the other's.
public bool launch_runs(PathRoot r, uint2 pixel)
{
    return full_launch(r) || !(sparse_paths(r) || walks_apart(r)) || !full_at(r, pixel);
}

// Whether the root's launch runs its view's full paths alone, or their companion wavelengths.
public bool full_launch(PathRoot r)
{
    return (may2(MAY2_SPARSE_PATHS) || may2(MAY2_MANIFOLDS)) && (r.light_flags & LIGHT_FULL_PATHS) != 0;
}

// Whether the root's launch runs paths of its view again (LIGHT_REPLAYS).
public bool replays_paths(PathRoot r)
{
    return may2(MAY2_MANIFOLDS) && (r.light_flags & LIGHT_REPLAYS) != 0;
}

// Whether the root's paths run in the slots of its view's full paths, a record of theirs each.
public bool full_slots(PathRoot r)
{
    return full_launch(r) || replays_paths(r);
}

// Whether the pipeline's paths may meet light that manifold next-event estimation takes, in their
// own launch or another's: such a light may reach them through the surfaces of solid glass.
public bool tracks_may()
{
    return may2(MAY2_MANIFOLDS) || (may(MAY_LAYERS) && may(MAY_INTERIORS) && may_any(MAY_DIRECTIONAL | MAY_LOCAL_LIGHTS));
}

// Whether the full paths of the root's view alone take that light (LIGHT_WALKS_APART).
public bool walks_apart(PathRoot r)
{
    return tracks_may() && (r.light_flags & LIGHT_WALKS_APART) != 0;
}

// Whether the root's paths are full ones that take it for every pixel of their block.
public bool walks_for_block(PathRoot r)
{
    return may2(MAY2_MANIFOLDS) && walks_apart(r) && full_launch(r);
}

// Whether the full path of `pixel` feeds the world cache under sparse paths: every one, or one of
// each 2 x 2 blocks' where full paths take the light through solid glass for smaller blocks
// (`walks_apart`). The others end in the cache as paths that are not full do.
public bool full_feeds(PathRoot r, uint2 pixel)
{
    if (!walks_apart(r))
        return true;
    uint2 block = pixel >> firstbitlow(r.block);
    uint h = pcg3d(uint3(block / 2, hash_combine(r.seed ^ FEED_STREAM, r.frame))).y;
    return all(block % 2 == uint2(h >> 31, (h >> 30) & 1));
}

// Whether the root's view runs sparse paths.
public bool sparse_paths(PathRoot r)
{
    return may2(MAY2_SPARSE_PATHS) && (r.cache_flags & CACHE_SPARSE) != 0;
}

// The columns and rows of the root's blocks (`PathRoot.block`) across the G-buffer.
public uint2 path_blocks(PathRoot r)
{
    return (r.gbuffer.extent + r.block - 1) >> firstbitlow(r.block);
}

// The columns and rows of pixels of block `block` inside the G-buffer.
uint2 block_side(PathRoot r, uint2 block)
{
    return min(r.gbuffer.extent - block * r.block, uint2(r.block));
}

// The pixel of block `block` whose full or update path runs this frame: one of the block's pixels
// inside the G-buffer, so every block has one however the extent cuts it. Each pixel of a whole
// block takes its turn once in as many frames as it has pixels, in an order drawn anew for each
// block and each such cycle (a random bijection of the index's bits), as ORCA's noise picks its
// sparse pixels at random; an order that repeats could fall into step with the camera's jitter, or
// with the frames that run update paths. A block the extent cuts takes its pixels in turn from a
// random one on. `stream` separates the orders of launches that may run in one frame.
public uint2 block_pixel(PathRoot r, uint2 block, uint stream = 0u)
{
    uint2 corner = block * r.block;
    uint2 side = block_side(r, block);
    uint n = side.x * side.y;
    uint seed = r.seed ^ BLOCK_STREAM ^ stream;
    if (n == r.block * r.block)
    {
        uint shift = firstbitlow(r.block);
        uint3 draw = pcg3d(uint3(block, seed + (r.frame >> 2 * shift)));
        uint offset = ((r.frame ^ draw.x) * (2 * draw.y + 1) + draw.z) & (n - 1);
        return corner + uint2(offset & (r.block - 1), offset >> shift);
    }
    uint offset = (r.frame + pcg3d(uint3(block, seed + r.frame / n)).x) % n;
    return corner + uint2(offset % side.x, offset / side.x);
}

// Whether `pixel` runs its block's full path.
public bool full_at(PathRoot r, uint2 pixel)
{
    return all(block_pixel(r, pixel >> firstbitlow(r.block)) == pixel);
}

// How many pixels the block that holds `pixel` has inside the G-buffer.
public uint block_size(PathRoot r, uint2 pixel)
{
    uint2 side = block_side(r, pixel >> firstbitlow(r.block));
    return side.x * side.y;
}

// A debug view of `pixel`'s G-buffer surface alone.
public void first_vertex_view<S : ISurfaces>(PathRoot r, uint2 pixel, inout Sampler rng)
{
    ViewConstants* v = r.view;
    float pre_exposure = v.exposure[v.exposure_slot].pre_exposure;
    PathVertex x1;
    bool surface = gbuffer_vertex(r.scene, v, r.gbuffer, pixel, x1);
    float3 radiance = float3(0.0);
    if (surface && r.mode == PATH_CAUSTICS)
    {
        // Hair takes no photon's light: it has no diffuse lobe.
        if (may(MAY_CAUSTICS) && r.caustics != nullptr && !shades_hair(x1.surface))
        {
            LayerVertex l = opaque_vertex(x1);
            Bsdf b = vertex_bsdf(x1, x1.surface.bsdf);
            float width = cone_width(camera_cone(v), eye_distance(v, x1));
            radiance = pre_exposure * caustic_gather<S>(r, l, b, false, WalkExitScatter(), width, rng);
        }
    }
    else if (surface && r.mode != PATH_ORIGIN_BIAS)
    {
        CacheCell cell = cache_cell(r.cache, r.scene, x1.surface.position, cache_normal(x1.surface), rng.next4().xyz, true);
        float3 cached;
        bool found = cache_lookup(r.cache, r.scene, cell, x1.surface.position, cache_normal(x1.surface), rng, cached);
        if (r.mode == PATH_CACHE)
        {
            BsdfParams p = x1.surface.bsdf;
            float3 albedo = shades_hair(x1.surface) ? strand_bsdf(r.scene, x1).mean_albedo(p) : bsdf_mean_albedo(p);
            radiance = pre_exposure * albedo * cached;
        }
        else
            radiance = float3(float(cell.level), found ? 1.0 : 0.0, unit_float(cache_hash(cell.key) * 2654435761u));
    }
    float4 out = float4(r.mode == PATH_CACHE_LOD ? radiance : apply_hdr_ceiling(radiance), surface ? 1.0 : 0.0);
    if (r.mode == PATH_ORIGIN_BIAS)
        out = float4(surface ? length(vertex_origin(x1, x1.surface.normal) - x1.surface.position) : 0.0, 0.0, 0.0, out.a);
    r.radiance.store(pixel, float4(quantize_half(out.rgb, 0.5), out.a));
    r.feedback.store(pixel, uint2(NO_LIGHT, fed_word(surface ? eye_distance(v, x1) : 0.0, 0)));
}

// Whether light leaves surface `g` as a caustic: smoother than CHAIN_ROUGHNESS here, of a
// section material that casts, and one the caustic photons of `r` start from, which a section
// the cook ranks as a caster holds once its copy's caster entry lists its cluster. A far chain
// step holds no entries; a producer entry's clusters are listed by their material. False
// without photons, whose light BSDF rays then carry. `drawn` is a surface of the G-buffer, any
// other a ray's hit.
public bool surface_chains(PathRoot r, GSurface g, bool drawn)
{
    SceneRoot* s = r.scene;
    if (r.caustics == nullptr || !(g.bsdf.specular_roughness < CHAIN_ROUGHNESS) || g.material == MATERIAL_NONE)
        return false;
    PhotonSourceGpu* source = r.caustics.source;
    uint producer;
    if (hit_producer(s, g.instance, producer))
    {
        uint m = g.cluster == NO_CLUSTER ? g.material : traced_material(s, g.instance, g.cluster);
        return m != MATERIAL_NONE && (s.materials[m].flags & MATERIAL_CASTER) != 0
            && source.entries[s.producers[producer].emissive].count > 0;
    }
    if ((g.instance & COPY_FAR) != 0)
        return false;
    // The entries list the clusters of the model rays trace, which is not always the drawn one.
    InstanceGpu base = slot_record(s, copy_slot(g.instance));
    uint step = copy_step(s, g.instance);
    InstanceGpu inst = traced_step_record(s, base, step);
    if (drawn && r.gbuffer.traced == 0 && step_record(s, base, step).model != inst.model)
        return false;
    ModelGpu* model = s.models + inst.model;
    // A shape mesh's sections are never ranked as casters: copies that cast keep their own
    // clusters.
    MeshGpu* mesh = cluster_mesh(s, model, g.element).mesh;
    if (mesh.casters.count == 0 || inst.first_emissive == NO_EMISSIVE)
        return false;
    ClusterRef cr = s.clusters[g.cluster];
    Cluster c = load_cluster(cr.page, cr.local);
    uint rank = mesh.casters.ranks[c.section];
    if (rank == NO_RANK || mesh.emissive.count + rank >= inst.emissive_count)
        return false;
    if ((s.materials[section_material(s, inst, model, c.section)].flags & MATERIAL_CASTER) == 0)
        return false;
    EmissiveSelection e = source.entries[inst.first_emissive + mesh.emissive.count + rank];
    uint p = list_position(e, g.cluster, cr.mesh_cluster);
    return p < e.count && list_step(e, p) > 0.0;
}

// What a vertex's diffuse lobes give a reference photon along `wi`: its BSDF's, or a walk
// exit's.
struct PhotonReceiver : IPhotonReceiver
{
    Bsdf b;
    float3 n;                       // the shading normal
    bool exit;
    WalkExitScatter walk;

    float3 diffuse(float3 wi)
    {
        float c = abs(dot(n, wi));
        if (!(c > 0.0))
            return float3(0.0);
        if (exit)
            return walk.eval(wi) / c;
        float3 d;
        b.eval(wi, d);
        return d / c;
    }
}

// What vertex `l`, prepared as `b`, gathers of the caustic photons' light by its diffuse lobes,
// a walk's exit (`exit_scatter`) by its own; `width` m is its footprint. The grid's irradiance
// takes the lobes' albedo, a thin wall's diffuse transmission that of the side behind it; the
// reference's map evaluates them per photon. Draws eight sampler dimensions.
float3 caustic_gather<S : ISurfaces>(PathRoot r, LayerVertex l, Bsdf b, bool exit, WalkExitScatter exit_scatter, float width, inout Sampler rng)
{
    CausticsGpu* g = r.caustics;
    float4 u = rng.next4();
    float4 u_back = rng.next4();
    GSurface x = l.x.surface;
    float3 n = dot(x.geometric_normal, l.x.view) < 0.0 ? -x.geometric_normal : x.geometric_normal;
    bool thin = !exit && thin_walled(x);
    if (maps_photons(g))
    {
        PhotonReceiver receiver = { b, x.normal, exit, exit_scatter };
        return map_radiance(g, x.position, n, thin, receiver);
    }
    float3 front = exit ? exit_scatter.eval(exit_scatter.n) * PI : b.diffuse_reflection();
    float3 back = thin ? b.diffuse_transmission() : float3(0.0);
    return grid_gather(g, r.scene, x.position, n, front, back, width, u, u_back);
}

// Separates a photon's samples from every other stream.
public static const uint PHOTON_STREAM = 0xB5297A4D;

// Rows of the photon dispatch's sampler grid.
public static const uint PHOTON_ROW = 4096;

// How photon `index` starts: its caster cluster's aim cell, the first vertex's hit and corners,
// its flux and the interiors around it, the direction it arrives along and the light's feedback
// id.
public struct PhotonStart
{
    uint cell;
    Hit hit;
    float3 positions[3];
    float3 flux;
    Interior interior;
    float3 dir;
    float3 point;
    bool directional;        // the light is a directional light
}

// The shadow ray from a photon's start toward its light, in mode SHADOW_PHOTON.
public struct PhotonRay
{
    float3 origin;
    float3 dir;
    float t_max;
}

// Where photon `index` of a frame whose casters have weight starts: a caster entry by its weight,
// a cluster of its list by its fixed-point step, a triangle uniform by index and a point uniform in
// it, at a density per m^2 among the frame's photons. Counts the photon started, and from its
// cluster's aim cell. False for one that starts nowhere.
public struct PhotonCaster
{
    uint cell;               // its cluster's aim cell, or AIM_NONE
    uint instance_index;
    uint cluster_id;
    uint triangle;
    float2 barycentrics;
    float3 point;
    float3 normal;           // the triangle's geometric normal
    float density;
    float origin_scale;      // m: coordinate scale for ray origins
    uint material;           // the triangle's section material
    float3 positions[3];
}

public bool photon_caster(PathRoot r, uint index, inout Sampler rng, out PhotonCaster k)
{
    k = PhotonCaster();
    k.cell = AIM_NONE;
    SceneRoot* s = r.scene;
    CausticsGpu* g = r.caustics;
    PhotonSourceGpu* source = g.source;
    float pick = rng.next();
    uint2 bits = uint2(rng.next_bits(), rng.next_bits());
    float2 u = rng.next2();
    uint entry = upper_bound(source.cdf, source.entry_count, below(pick, source.total));
    count_started(g);
    EmissiveSelection e = source.entries[entry];
    float chosen = source.cdf[entry] - (entry > 0 ? source.cdf[entry - 1] : 0.0);
    if (e.count == 0)
        return false;
    uint pos = upper_bound(e.cdf, e.count, mulhi(bits.x, 0xffffffffu));
    // The aim cells steer the grid's photons by what the real-time view reads; the reference's
    // map counts every deposit as seen, so its photons leave them alone.
    uint first = source.firsts[entry];
    if (!maps_photons(g) && first != AIM_NO_LIST)
        k.cell = source.cells[first + pos];
    count_aimed(source, k.cell);
    uint triangles, alpha_first;
    if (!list_cluster(s, e, entry, pos, k.instance_index, k.cluster_id, triangles, alpha_first) || triangles == 0)
        return false;
    k.triangle = mulhi(bits.y, triangles);
    TracedTriangle t;
    if (!traced_triangle(s, k.instance_index, k.cluster_id, k.triangle, false, t))
        return false;
    float area = traced_area(t, k.normal);
    if (!(area > 0.0))
        return false;
    float su = sqrt(u.x);
    k.barycentrics = float2(u.y * su, su - u.y * su);
    k.point = traced_point(t, k.barycentrics);
    k.density = chosen / source.total * list_step(e, pos) / float(triangles) / area;
    k.origin_scale = traced_scale(t);
    k.material = t.material;
    k.positions = t.corners.position;
    return true;
}

// The lights a photon draws but directional ones, of which it draws one more, to keep one of them all
// by the light each sends its caster's point.
public static const uint PHOTON_LIGHT_DRAWS = 8;

// How the photon from `k` starts where light `c`, a light but the environment, was drawn from its
// point: its flux, the light's radiance x the point's cosine to it over both densities and the
// frame's photon count; the interiors that hold the light; its first vertex as a ray from the
// light reaches it; and the shadow ray toward the light, which `ray` holds. False for one that
// starts with no flux.
public bool photon_lit(PathRoot r, PhotonCaster k, ResolvedLightSample c, out PhotonStart p, out PhotonRay ray)
{
    p = PhotonStart();
    ray = PhotonRay();
    SceneRoot* s = r.scene;
    LightSetGpu* set = r.set;
    p.cell = k.cell;
    if (!(c.pdf > 0.0) || c.kind == LIGHT_SAMPLE_ENVIRONMENT)
        return false;
    float cos_y = abs(dot(k.normal, c.dir));
    float3 l = c.kind == LIGHT_SAMPLE_DIRECTIONAL ? disc_radiance(set, c.light, c.dir) : c.radiance;
    float3 flux = l * (cos_y / (c.pdf * k.density * float(photons_started(r.caustics))));
    if (!any(flux > 0.0) || !all(isfinite(flux)))
        return false;
    p.interior = Interior(r.caustics.source.interiors[c.light]);
    p.directional = c.kind == LIGHT_SAMPLE_DIRECTIONAL;

    // The first vertex as a ray from the light resolves it.
    p.dir = -c.dir;
    p.point = k.point;
    Hit h = Hit();
    h.hit = true;
    h.triangle = true;
    h.instance_index = k.instance_index;
    h.cluster_id = int(k.cluster_id);
    h.primitive_index = k.triangle;
    h.barycentrics = k.barycentrics;
    h.front_face = dot(k.normal, p.dir) < 0.0;
    // The class a ray that met the triangle would find.
    uint entry_producer;
    h.custom_index = hit_producer(s, k.instance_index, entry_producer) ? s.producers[entry_producer].class_id : 0;
    h.class_id = class_of(scene_traced(s), h.custom_index, k.instance_index, h.cluster_id);
    p.hit = h;
    p.positions = k.positions;

    float3 y = k.point;
    SurfaceOrigin o = { 0.0, 0.0, k.origin_scale };
    float3 origin = ray_origin(y, k.normal, c.dir, o);
    ray.origin = origin;
    ray.dir = c.dir;
    ray.t_max = c.distance;
    if (isfinite(c.distance))
    {
        float3 to = c.point - origin;
        float length_to = length(to);
        if (length_to > 0.0)
            ray.dir = to / length_to;
        ray.t_max = ray_reach(c.point, length_to);
    }
    p.flux = flux;
    return true;
}
