// The path tracer's common path: the whole vertex of a plain opaque hit, which its hit shader
// runs from the path's hot state, and what a ray that met nothing adds.
//
// A vertex resolves its surface, takes the medium along its ray, prepares its BSDF once, adds what
// its surface emits where its stage is made for emitters, ends in the world cache where the cache
// holds its light, picks one light from a stream of candidates weighed as they are drawn, leaves
// the pick as a pending shadow job, samples its next ray and stores the hot state. What interiors,
// layers and walks add is folded by the mask where a scene holds none of them, and the vertices
// in a medium and where a walk leaves run in callables of their own.
module vertex;

import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_shaders.sampling;
import orr_shaders.pipeline;
import orr_shaders.trace;
import orr_color.luminance;
import orr_scene.hit;
import orr_scene.tables;
import orr_scene.lights;
import orr_scene.surface;
import orr_scene.candidates;
import orr_scene.gbuffer;
import orr_lighting.bsdf;
import orr_lighting.hair;
import orr_lighting.media;
import orr_lighting.environment;
import orr_lighting.froxels;
import orr_lighting.light_sampling;
import orr_lighting.learned_light;
import orr_lighting.shadow;
import orr_lighting.specialize;
import orr_lighting.world_cache;
import orr_lighting.path;
import orr_lighting.path.common;
import orr_lighting.path.state;
import orr_lighting.interiors;
import orr_lighting.subsurface;
import orr_lighting.caustics;
import orr_scene.producer;
import orr_scene.splats;
import orr_lighting.spectrum;
__exported import orr_lighting.path.facet;

// The hot words of the slice's `slot`th path.
public PathWords path_hot(PathRoot r, uint slot)
{
    PathWords at = { r.launch.hot + slot * (UNIFORM_REORDER ? 1 : PATH_HOT_WORDS), r.slice_count };
    return at;
}

// The record of the slice's `slot`th path: a view's, an update path's or a photon's.
public uint4* path_record(PathRoot r, uint slot)
{
    uint words = from_update(r) ? PATH_UPDATE_RECORD_WORDS : from_photon(r) ? PATH_PHOTON_RECORD_WORDS : PATH_VIEW_RECORD_WORDS;
    if (may2(MAY2_SPARSE_PATHS) && from_view(r))
        words = PATH_SPARSE_VIEW_RECORD_WORDS;
    if (full_slots(r))
        words = PATH_FULL_RECORD_WORDS + (may2(MAY2_SPARSE_PATHS) ? SPARSE_FEEDS * SPARSE_FEED_WORDS : 0);
    return r.launch.records + slot * words;
}

// The pixel of `slot`'s path: its item's, in a launch over a view's companions its hero's, or in a
// launch over the full paths' slots the one its raygen kept (`start_full_pixel`).
public uint2 slot_pixel(PathRoot r, uint slot)
{
    uint item = r.slice_base + slot;
    if (companion_launch(r))
    {
        CompanionList* list = r.launch.companions;
        item = companion_item(list.entries[min(item, list.capacity - 1)].x);
    }
    else if (full_slots(r))
        return load_coherent(path_record(r, slot) + FULL_PIXEL_AT).xy;
    return item_pixel(r, item);
}

// The pixel of the path that starts in `slot` of a launch over the full paths' slots: a full path,
// or one that runs again (`ReplayList`). The path's record keeps it for `slot_pixel`: the divisions
// that say which one of its block's a full path's is would be in every shader of the pipeline
// otherwise.
public uint2 start_full_pixel(PathRoot r, uint slot)
{
    uint item = r.slice_base + slot;
    uint2 pixel;
    if (replays_paths(r))
    {
        uint word = r.launch.replays.pixels[item];
        pixel = uint2(word & 0xffff, word >> 16);
    }
    else
        pixel = full_pixel(r, item);
    store_coherent(path_record(r, slot) + FULL_PIXEL_AT, uint4(pixel, 0, 0));
    return pixel;
}

// The words of the cell that the view path in `slot` feeds from its `opaque`th opaque vertex, at a
// hit that HOT_ARRIVED marks: one of a `full` path's, or the only one of another's.
public uint4* sparse_feed_words(PathRoot r, uint slot, uint opaque, bool full)
{
    return path_record(r, slot) + (full || replays_paths(r) ? FULL_FEEDS_AT + (opaque - 1) * SPARSE_FEED_WORDS : SPARSE_FEED_AT);
}

// Whether `feed` holds a cell its path feeds.
bool sparse_feed_set(uint4* feed)
{
    return (load_coherent(feed + 1).w & SPARSE_FEED_SET) != 0;
}

// Whether the view path in `slot`, whose flags are `flags`, may end in the cache's cell
// `key` at its `opaque`th opaque vertex under sparse paths, as `last` says at the last its root lets
// it take. A block's full path goes on past its first bounce, as ORCA's sparse paths do, and like an
// update path no path ends in the cell it last fed, `fed`, nor in one above it (`cache_key_over`).
bool sparse_may_end(PathRoot r, uint slot, uint flags, uint opaque, bool last, uint2 key, out uint3 fed)
{
    fed = uint3(0);
    uint4* feed = sparse_feed_words(r, slot, 1, full_launch(r));
    if ((flags & HOT_ARRIVED) != 0)
    {
        // Another path feeds from this vertex on, and only where it doesn't end here.
        if (!full_launch(r))
            return true;
        // The last vertex it fed: one that scattered too little to weigh light by fed none.
        uint at = min(opaque - 1, SPARSE_FEEDS);
        while (at > 1 && !sparse_feed_set(sparse_feed_words(r, slot, at, true)))
            at--;
        // The first one's cell is yet to be found (SPARSE_FEED_GBUFFER). Only at its last bounce may
        // the path end in what may be that cell: it would lose the light there otherwise.
        if (at <= 1)
            return last;
        feed = sparse_feed_words(r, slot, at, true);
    }
    uint w = load_coherent(feed + 1).w;
    if ((w & SPARSE_FEED_SET) != 0)
        fed = uint3(load_coherent(feed).xy, w >> SPARSE_FEED_CARRY_SHIFT);
    return !cache_key_over(key, fed);
}

// The cold words of the slice's `slot`th path, where the scene may hold a layer or an interior.
public uint4* path_cold(PathRoot r, uint slot)
{
    return r.launch.cold + slot * path_cold_words();
}

// The manifold words of the slice's `slot`th path, where its pipeline may walk a manifold.
public uint4* path_manifold(PathRoot r, uint slot)
{
    return r.launch.manifold + slot * path_manifold_words();
}

// The chain words of the slice's `slot`th path (PATH_CHAIN_WORDS), where its paths may gather
// caustic photons.
uint4* path_chain(PathRoot r, uint slot)
{
    return r.launch.chain + slot * PATH_CHAIN_WORDS;
}

// The words the slice's `slot`th path keeps of its bounce (PATH_BOUNCE_WORDS), where launches of
// their own run the bounces.
public uint4* path_bounce(PathRoot r, uint slot)
{
    return r.launch.bounces + slot * PATH_BOUNCE_WORDS;
}

// The words the slice's `slot`th path keeps where its group of threads leaves it for another launch
// (PATH_PACKED_WORDS).
public uint4* path_packed(PathRoot r, uint slot)
{
    return r.launch.bounces + slot * PATH_PACKED_WORDS;
}

// The spectral words of the slice's `slot`th path (`PathSpectral`), where its paths may split by
// wavelength.
public uint4* path_spectral(PathRoot r, uint slot)
{
    return r.launch.spectral + slot * PATH_SPECTRAL_WORDS;
}

// The debug word of the slice's `slot`th path, where its pipeline may show a debug view: what the
// DielectricLayer view shows of a first layer, its reflected and transmitted luminance with 1 in w,
// or 0 where the path's first vertex was none (`path_layer_view`).
public uint4* path_debug(PathRoot r, uint slot)
{
    return r.launch.debug + slot;
}

// Whether `r`'s paths are a view's under the DielectricLayer view: on pixels whose first vertex is
// a layer, the share of the layer's albedo it reflects and the share it transmits, and the layers
// the path met over the root's dielectric depth.
public bool path_layer_view(PathRoot r)
{
    return may(MAY_DEBUG) && from_view(r) && (r.dielectric_flags & DIELECTRIC_DEBUG_LAYER) != 0;
}

// Whether `r`'s paths split by wavelength at a dispersive layer: a view's, its background layer's
// and the photons', with the view's dispersion on.
public bool path_disperses(PathRoot r)
{
    return may(MAY_DISPERSION) && (r.dielectric_flags & DIELECTRIC_DISPERSION) != 0 && !from_update(r);
}

// What `slot`'s path in hot words `at` gathered in all: where it split by wavelength, through its
// wavelengths' transfer.
public float3 path_radiance(PathRoot r, uint slot, PathWords at)
{
    float3 pending = asfloat(load_coherent(at + 3).xyz);
    if (path_disperses(r))
        return spectral_radiance(path_spectral(r, slot), pending);
    return pending;
}

// What of that each of the other pixels of its block takes too, where it is the block's full path; or
// the light a path that runs again runs for (`add_replayed`).
public float3 path_walked(PathRoot r, uint slot)
{
    return walks_for_block(r) || replays_paths(r) ? asfloat(load_coherent(path_record(r, slot) + FULL_WALKS_AT).xyz) : float3(0.0);
}

// Keeps apart, for the other pixels of the block of `slot`'s path (`path_walked`), `added`, which its
// radiance holds: light that only full paths take (LIGHT_WALKS_APART). How many times the light
// counts in the image: once from where the path takes it for its own pixel alone (`walk_alone`).
public float add_walked(PathRoot r, uint slot, float3 added)
{
    if (!walks_for_block(r))
        return 1.0;
    uint4* at = path_record(r, slot) + FULL_WALKS_AT;
    uint4 walked = load_coherent(at);
    if (walked.w == FULL_WALKS_ALONE)
        return 1.0;
    if (path_disperses(r))
        added *= load_transfer(path_spectral(r, slot));
    store_coherent(at, uint4(asuint(asfloat(walked.xyz) + added), 0));
    return float(block_size(r, slot_pixel(r, slot)));
}

// Keeps `added`, the light of a directional, sphere or rect light that a tracked ray met and no
// estimate owns, for the pixel of `slot`'s path where it runs again for that light alone.
public void add_replayed(PathRoot r, uint slot, float3 added)
{
    if (!replays_paths(r))
        return;
    uint4* at = path_record(r, slot) + FULL_WALKS_AT;
    if (path_disperses(r))
        added *= load_transfer(path_spectral(r, slot));
    store_coherent(at, uint4(asuint(asfloat(load_coherent(at).xyz) + added), 0));
}

// Starts what the full path of `slot` gathers for its block of manifold walks' light with none, and
// with that light its own pixel's `alone` (FULL_WALKS_ALONE) or 0; and what a path that runs again
// gathers of its own (`add_replayed`).
public void start_walked(PathRoot r, uint slot, uint alone)
{
    if (walks_for_block(r) || replays_paths(r))
        store_coherent(path_record(r, slot) + FULL_WALKS_AT, uint4(0, 0, 0, alone));
}

// Marks that the full path of `slot`, which walks for its block (`walks_for_block`), takes the
// light of manifold walks for its own pixel alone from here on: where a path of its block's other
// pixels ends in the world cache, which holds that light.
public void walk_alone(PathRoot r, uint slot)
{
    uint4* at = path_record(r, slot) + FULL_WALKS_AT;
    store_coherent(at, uint4(load_coherent(at).xyz, FULL_WALKS_ALONE));
}

// Whether `r`'s paths gather caustic photons, whose light past chain vertices is then the
// photons': a view's, its background layer's or its update paths', outside a mode of one
// technique, where the frame's photons ran.
public bool path_caustics(PathRoot r)
{
    return may(MAY_CAUSTICS) && !from_photon(r) && r.caustics != nullptr && !mode_counts(r).one_technique;
}

// Whether a light manifold next-event estimation takes (`walks_kind`) may reach `r`'s paths
// through the surfaces of solid glass by it, in this launch.
public bool path_manifolds(PathRoot r)
{
    return may2(MAY2_MANIFOLDS) && path_tracks(r) && (!walks_apart(r) || full_slots(r));
}

// As `path_manifolds`, in this launch or in that of the view's full paths (LIGHT_WALKS_APART): the
// paths then tell the light that estimation takes or may own from the rest, which each launch takes.
public bool path_tracks(PathRoot r)
{
    return (may2(MAY2_MANIFOLDS) || walks_apart(r)) && (r.set.directional_count != 0 || (may(MAY_LOCAL_LIGHTS) && r.set.local_lights != 0));
}

// One in how many jobs of update paths whose light may come through the surfaces of solid glass
// looks for it there: the world cache's cells blend many of them.
static const uint UPDATE_WALKS = 8;
// And of those of scatters in a medium, whose seeds look for more than one way through the glass.
static const uint SCATTER_WALKS = 16;
static const uint UPDATE_WALK_STREAM = 0x7F4A7C15;

// What the light that comes through the surfaces of solid glass weighs in the job of a vertex of
// `pixel`'s path whose sampler is at `dimension`: the reciprocal of the job's chance to look for it,
// or 0 where it doesn't, and takes its light's straight way alone. One in `walks` jobs of an update
// path looks. A path that runs again takes no job's light.
float walk_share(PathRoot r, uint2 pixel, uint dimension, uint walks = UPDATE_WALKS)
{
    if (!path_manifolds(r) || replays_paths(r))
        return 0.0;
    if (!from_update(r))
        return 1.0;
    Sampler rng = Sampler(pixel, r.frame, r.seed ^ UPDATE_WALK_STREAM);
    rng.dimension = dimension;
    return rng.next() < 1.0 / float(walks) ? float(walks) : 0.0;
}

// Whether light pick `k` is a directional light's, which no ray reaches from inside an interior
// but through its surfaces: a walking job's light toward one comes by its walk alone. A point on a
// sphere, point or rect light may lie in the interior itself, which the job's ray then reaches.
bool far_light(LightPick k)
{
    return !isfinite(k.distance);
}

// Whether manifold next-event estimation takes a light pick of kind `kind` (LIGHT_SAMPLE_*) through
// the surfaces of solid glass: a directional light's, toward its direction, and a shadowed sphere,
// point or rect light's, toward the point drawn on it, where the paths may meet one.
bool walks_kind(uint kind)
{
    return kind == LIGHT_SAMPLE_DIRECTIONAL || (may(MAY_LOCAL_LIGHTS) && (kind == LIGHT_SAMPLE_SPHERE || kind == LIGHT_SAMPLE_RECT || kind == LIGHT_SAMPLE_POINT));
}

// Whether a light pick or candidate of kind `kind` is of a sphere, point or rect light.
bool lamp_kind(uint kind)
{
    return kind != LIGHT_SAMPLE_DIRECTIONAL && walks_kind(kind & ~LIGHT_SAMPLE_UNSHADOWED);
}

// The interior list cold words `at` hold.
public Interior load_interior(uint4* at)
{
    Interior i = Interior();
    i.entries = load_coherent(at);
    i.count = 0;
    for (uint k = 0; k < INTERIOR_ENTRIES; k++)
    {
        i.count += i.entries[k] != MATERIAL_NONE ? 1 : 0;
        if (may2(MAY2_MEDIUM_TEXTURES))
            i.points[k] = asfloat(load_coherent(at + 1 + k));
    }
    return i;
}

// Stores interior list `i` in cold words `at`, with its innermost medium's extinction, which
// depends on the material and where the path entered it alone: what the stages that do not change
// the list read of it.
void store_interior(SceneRoot* s, uint4* at, Interior i)
{
    store_list(at, i);
    float3 sigma = float3(0.0);
    float4 scatter = float4(0.0);
    if (i.count > 0)
    {
        uint m = i.innermost();
        InteriorMedium im = interior_medium(s, m, i.point(m));
        sigma = im.sigma_t;
        if (may(MAY_SCATTERING))
            scatter = float4(im.sigma_s, im.anisotropy);
    }
    uint4* last = at + interior_list_words();
    store_coherent(last, uint4(load_coherent(last).x, asuint(sigma)));
    if (may(MAY_SCATTERING))
        store_coherent(at + cold_scatter_word(), asuint(scatter));
}

// The medium of the innermost interior of list `i`, none where it is empty, and `store_interior`
// of the list with it where `stores`: what a vertex that leaves an interior or looks past its
// surface takes of the list outside, its medium drawn once.
InteriorMedium outside_medium(SceneRoot* s, uint4* at, Interior i, bool stores)
{
    InteriorMedium im = { float3(0.0), float3(0.0), 0.0 };
    if (i.count > 0)
    {
        uint m = i.innermost();
        im = interior_medium(s, m, i.point(m));
    }
    if (!stores)
        return im;
    store_list(at, i);
    uint4* last = at + interior_list_words();
    store_coherent(last, uint4(load_coherent(last).x, asuint(im.sigma_t)));
    if (may(MAY_SCATTERING))
        store_coherent(at + cold_scatter_word(), asuint(float4(im.sigma_s, im.anisotropy)));
    return im;
}

// Stores interior list `i` in words `at`: its entries, then where each was entered.
public void store_list(uint4* at, Interior i)
{
    store_coherent(at, i.entries);
    if (!may2(MAY2_MEDIUM_TEXTURES))
        return;
    for (uint k = 0; k < INTERIOR_ENTRIES; k++)
        store_coherent(at + 1 + k, asuint(i.points[k]));
}

// `store_interior` of list `i` whose innermost interior's medium is `im`.
void store_interior_medium(uint4* at, Interior i, InteriorMedium im)
{
    store_list(at, i);
    uint4* last = at + interior_list_words();
    store_coherent(last, uint4(load_coherent(last).x, asuint(im.sigma_t)));
    if (may(MAY_SCATTERING))
        store_coherent(at + cold_scatter_word(), asuint(float4(im.sigma_s, im.anisotropy)));
}

// The innermost interior of the list whose entries are `entries`, innermost last.
public uint innermost_of(uint4 entries)
{
    uint m = MATERIAL_NONE;
    for (uint k = 0; k < INTERIOR_ENTRIES; k++)
    {
        if (entries[k] != MATERIAL_NONE)
            m = entries[k];
    }
    return m;
}

// The extinction of the innermost interior's medium, which cold words `at` keep.
public float3 interior_sigma(uint4* at)
{
    return asfloat(load_coherent(at + interior_list_words()).yzw);
}

// The offset of the origin of the ray whose path's hot words are `at` from the surface point it
// leaves, which the words keep as `pack_signed9e5` packs it.
public float3 ray_offset(PathWords at)
{
    return unpack_signed9e5(load_coherent(at + 2).z);
}

// How far a ray along unit `dir`, `t` m long, whose path's hot words are `at` ran through the
// medium it left its vertex in: from the vertex's surface, which the ray's origin lies off. A
// camera ray has none.
float inside_length(PathWords at, float3 dir, float t)
{
    return length(ray_offset(at) + dir * t);
}

// The normal the vertex a path's ray left draws its directional lights at (`vertex_nee_normal`), of
// its flags `flags` and second hot word `w1`: none (0) where the ray left a point in a medium.
float3 left_normal(uint flags, uint4 w1)
{
    if (may_scatter() && (flags & HOT_MEDIUM) != 0)
        return float3(0.0);
    if (any_side_may() && (flags & HOT_ANY_SIDE) != 0)
        return float3(0.0);
    return oct_decode_snorm16(w1.y);
}

// Whether a vertex may draw its directional lights with no normal (HOT_ANY_SIDE): inside an
// interior (`any_side_nee`), on a thin wall that passes light through or on hair (`two_sided_nee`).
bool any_side_may()
{
    return may2(MAY2_MANIFOLDS) || may(MAY_SUBSURFACE) || may2(MAY2_HAIR);
}

// Whether the ray of a path with flags `flags` left a strand of hair, which alone draws its lights
// with no normal and has no diffuse lobe. The rays of glossy lobes off a thin wall that passes light
// through, and off a surface inside an interior, look the same.
bool left_strand(uint flags)
{
    return may2(MAY2_HAIR) && (flags & (HOT_ANY_SIDE | HOT_DIFFUSE)) == HOT_ANY_SIDE;
}

// Whether a view's vertex where a photon deposits, of a stage that runs a `LAYER` or not and
// `inside` an interior, draws its directional lights with no normal (`any_side_nee`).
bool any_side_nee_at(bool inside, bool layer)
{
    return may2(MAY2_MANIFOLDS) && !layer && inside;
}

// Whether `r`'s vertex of a stage that runs a `LAYER` or not, which lies `inside` an interior,
// draws its directional lights with no normal: an opaque vertex there takes a directional light by
// the direction its walk bends it to, which may lie in front of its surface where the light's own
// lies behind it, so its choice of light cannot turn on the light's own side.
bool any_side_nee(PathRoot r, bool inside, bool layer)
{
    return may2(MAY2_MANIFOLDS) && !layer && inside && path_manifolds(r) && !from_photon(r);
}

// The layers a path met, which its cold words `at` count in the low bits of the last word of their
// list, below what a path that leaves manifold walks to its view's full paths keeps: whether it left
// a light that a tracked ray met (`leave_light`), and of its ray's track (`track_apart`) the surfaces
// of solid glass the ray crossed, and whether next-event estimation had a chance to run at the vertex
// the track starts at.
static const uint MET_LAYERS_MASK = 0x07ffffffu;
static const uint APART_LEFT = 1u << 27;
static const uint APART_CROSSED_SHIFT = 28;
static const uint APART_NEE = 1u << 31;

// The word that keeps them, of the path in `slot`, and the surfaces its ray crossed as it says.
uint apart_track(PathRoot r, uint slot)
{
    return load_coherent(path_cold(r, slot) + interior_list_words()).x;
}

uint apart_crossed(uint word)
{
    return (word & ~APART_NEE) >> APART_CROSSED_SHIFT;
}

public uint met_layers(uint4* at)
{
    return load_coherent(at + interior_list_words()).x & MET_LAYERS_MASK;
}

void store_met_layers(uint4* at, uint layers)
{
    uint4* last = at + interior_list_words();
    uint4 w = load_coherent(last);
    store_coherent(last, uint4((w.x & ~MET_LAYERS_MASK) | layers, w.yzw));
}

// `manifold_track` of a path in hot words `at` with cold words `cold` that leaves manifold walks to
// its view's full paths: it keeps how many surfaces the ray crossed and whether next-event estimation
// had a chance to run at its first vertex, and no more.
void track_apart(PathWords at, uint4* cold)
{
    uint4* last = cold + interior_list_words();
    uint4 w = load_coherent(last);
    uint kept = w.x & (MET_LAYERS_MASK | APART_LEFT);
    uint track = w.x - kept;
    if (asfloat(load_coherent(at + 3)).w > 0.0)
        track = halves(load_coherent(at + 1).w).y != 0.0 ? APART_NEE : 0u;
    w.x = kept | (track + (1u << APART_CROSSED_SHIFT));
    store_coherent(last, w);
}

// Marks that `slot`'s path, which leaves manifold walks to its view's full paths, left a light that
// its tracked ray met, for `view_paths` to list its pixel (LIGHT_REPLAYS).
public void leave_light(PathRoot r, uint slot)
{
    uint4* last = path_cold(r, slot) + interior_list_words();
    uint4 w = load_coherent(last);
    store_coherent(last, uint4(w.x | APART_LEFT, w.yzw));
}

// Whether it did.
public bool left_light(PathRoot r, uint slot)
{
    return tracks_may() && walks_apart(r) && !path_manifolds(r) && (apart_track(r, slot) & APART_LEFT) != 0;
}

// Starts `slot`'s path in the interiors around the eye at its pixel's near-plane point, which the
// layer guides list, its cold words empty but for them; or, `behind`, in those around the G-buffer's
// surface, past the surfaces the camera ray crosses up to it, for a path that starts there. Its hot
// words say whether its camera ray takes their medium, which it returns: where it lies in one and
// the frame has no froxels, which otherwise hold the ray's segment as media apply composes it, and
// its first vertex takes the interiors on (HOT_INTERIOR_HELD). A path behind marks its offset word for
// its first vertex, which takes no medium along the camera ray: what lies before the surface, its
// layers and their interiors' media, is the layer chain's to weigh. Only a frosted-glass pass's
// paths (MAY_FROST) and update paths (MAY_UPDATE) may start behind.
public bool path_eye_interior<S : ISurfaces>(PathRoot r, uint slot, bool behind)
{
    uint2 pixel = slot_pixel(r, slot);
    uint4* cold = path_cold(r, slot);
    store_coherent(cold + interior_list_words(), uint4(0));
    Interior interior = Interior(r.layers[pixel.y * r.gbuffer.extent.x + pixel.x].near_interior);
    PathWords at = path_hot(r, slot);
    if (may_any(MAY_FROST | MAY_UPDATE) && behind)
    {
        PathStart start = pinhole_start(r.view, r.gbuffer, pixel, true);
        if (isfinite(start.t_max))
            surface_crossings<S>(r.scene, r.view, start.origin, start.dir, start.t_max, interior);
        uint4 w2 = load_coherent(at + 2);
        store_coherent(at + 2, uint4(w2.xy, 1, w2.w));
    }
    store_interior(r.scene, cold, interior);
    uint4 w0 = load_coherent(at);
    bool carries = interior.count > 0 && !has_froxels(r);
    uint flags = w0.w & ~(HOT_INTERIOR | HOT_INTERIOR_HELD);
    if (interior.count > 0)
        flags |= carries ? HOT_INTERIOR : HOT_INTERIOR_HELD;
    store_coherent(at, uint4(w0.xyz, flags));
    return carries;
}

// Starts `slot`'s path in the interiors at the point of a thin lens its camera ray leaves, its hot
// origin (`lens_interior`): its cold words empty but for them, and its hot words saying it lies in
// one. The callable a thin lens's path starts with where the pipeline's paths may lie in one.
public void path_lens_interior<S : ISurfaces>(PathRoot r, uint slot)
{
    uint4* cold = path_cold(r, slot);
    PathWords at = path_hot(r, slot);
    store_coherent(cold + interior_list_words(), uint4(0));
    uint4 w0 = load_coherent(at);
    Interior interior = lens_interior<S>(r, asfloat(w0.xyz));
    store_interior(r.scene, cold, interior);
    if (interior.count > 0)
        store_coherent(at, uint4(w0.xyz, w0.w | (has_froxels(r) ? HOT_INTERIOR_HELD : HOT_INTERIOR)));
}

// A vertex's light lies in the interior the path does, which its cold words list.
static const uint PATH_MEDIUM = MATERIAL_NONE - 1;

// What a layer's vertex meets past its surface, for the light that comes through it and for its
// scatter where that crosses it: the innermost interior of the list past the crossing, MATERIAL_NONE
// where there is none, and its medium, drawn once for both.
struct LayerPast
{
    bool light;
    bool scatter;
    uint innermost;
    InteriorMedium medium;
}

// What sets a vertex's BSDF apart by what its surface is, as the stage that runs it knows it: an
// opaque surface, whose path passes no surface past it, or a layer of the dielectric class, whose
// transmission crosses into or out of the interior its section material bounds.
interface IVertexKind
{
    // What the vertex scatters by.
    associatedtype Shading : IBsdf;
    // The vertex `x`'s BSDF, its path inside the interiors its cold words `cold` list where
    // `inside`, starting the subsurface walks that bring its walk lobe's light where `walks`, and
    // a layer's IORs at wavelength `nm` where it is above 0.
    Shading prepare(PathRoot r, PathVertex x, uint4* cold, bool inside, bool walks, float nm, out LayerDispersion dispersion);
    // Whether it may have diffuse lobes, which take the caustic photons' light.
    bool diffuses();
    // Whether it is a layer with a dispersive side, and the section material that bounds its
    // interior.
    bool disperses(PathRoot r, uint4* cold, bool inside)
    {
        return false;
    }
    uint section()
    {
        return MATERIAL_NONE;
    }
    // The share of a layer of BSDF `b` that is glass, how light along `dir` goes straight on
    // through that share, by the chance `stray` as a stray ray, and whether it is an ideal window's.
    float glass(Shading b)
    {
        return 0.0;
    }
    // Whether a layer of BSDF `b` is glass alone, with nothing over it that reflects: going straight
    // on then leaves none of its light out.
    bool all_glass(Shading b)
    {
        return false;
    }
    BsdfDraw straight_on(Shading b, float3 dir, inout float stray)
    {
        return BsdfDraw();
    }
    bool ideal(Shading b)
    {
        return false;
    }
    // The slope a manifold walk crosses the surface at, whose BSDF `b` passes light on toward `dir`
    // (`face_slope`).
    float2 slope(PathVertex x, Shading b, float3 dir)
    {
        return float2(0.0);
    }
    // Whether light toward `dir`, where `light`, and scatter `s` cross the surface into the
    // interiors past it, and those interiors' medium.
    LayerPast meet(PathRoot r, uint4* cold, bool inside, float3 dir, bool light, BsdfSample s)
    {
        LayerPast past = { false, false, MATERIAL_NONE, InteriorMedium() };
        return past;
    }
    // The interiors past a scatter `s` of the vertex, in `cold`, which `past` met: whether the
    // path lies in one.
    bool cross(PathRoot r, BsdfSample s, uint4* cold, bool inside, LayerPast past)
    {
        return inside;
    }
    // Whether light reaching the vertex comes through an interior, whose extinction goes in
    // `sigma`: the path's own, whose extinction `sigma` holds where `inside`, but past a surface
    // the light crosses, as `past` met it. That interior's medium goes in `medium`: MATERIAL_NONE
    // where the light comes through none, PATH_MEDIUM where through the path's own.
    bool toward_light(bool inside, LayerPast past, inout float3 sigma, out uint medium)
    {
        medium = inside ? PATH_MEDIUM : MATERIAL_NONE;
        return inside;
    }
    // How a manifold walk of a job whose light comes through the surface crosses it into the
    // interiors past it (MANIFOLD_LIST_PAST): the section material, with the top bit set where
    // the walk enters it, whose medium it enters at what it leaves in the walk's medium word of
    // manifold words `words`.
    uint across(uint4* words)
    {
        return MATERIAL_NONE;
    }
    // Whether it is a layer a manifold walk crosses (`walk_crosses`), where the paths may meet
    // one.
    bool on_face()
    {
        return false;
    }
    // Whether the vertex lies on a solid's back, inside the interior its material bounds.
    bool behind_solid(PathRoot r)
    {
        return false;
    }
    // The parameters `prepare` prepares the vertex `x`'s BSDF from, and in `exterior` the IOR of
    // the medium outside it.
    BsdfParams params(PathRoot r, PathVertex x, uint4* cold, bool inside, out float exterior)
    {
        exterior = 1.0;
        if (inside)
            exterior = interior_ior(r.scene, innermost_of(load_coherent(cold)));
        return x.surface.bsdf;
    }
}

// An opaque surface: in an interior its BSDF sees the interior's medium outside it.
struct OnOpaque : IVertexKind
{
    typealias Shading = Bsdf;

    Bsdf prepare(PathRoot r, PathVertex x, uint4* cold, bool inside, bool walks, float nm, out LayerDispersion dispersion)
    {
        dispersion = {};
        float exterior;
        BsdfParams p = params(r, x, cold, inside, exterior);
        Bsdf b = vertex_bsdf(x, p, exterior);
        b.walk_apart = walks;
        return b;
    }

    bool diffuses()
    {
        return true;
    }
}

// A strand of hair, whose BSDF is the same in any medium.
struct OnHair : IVertexKind
{
    typealias Shading = HairBsdf;

    HairBsdf prepare(PathRoot r, PathVertex x, uint4* cold, bool inside, bool walks, float nm, out LayerDispersion dispersion)
    {
        dispersion = {};
        return strand_bsdf(r.scene, x);
    }

    bool diffuses()
    {
        return false;
    }
}

// A layer `l`, prepared with the media on its two sides as the path's interiors give them, on a
// surface a manifold walk crosses where `face`.
struct OnLayer : IVertexKind
{
    LayerVertex l;
    bool face;

    typealias Shading = Bsdf;

    Bsdf prepare(PathRoot r, PathVertex x, uint4* cold, bool inside, bool walks, float nm, out LayerDispersion dispersion)
    {
        // A photon carries flux, which refraction leaves unscaled.
        return prepare_vertex(r.scene, l, inside ? load_interior(cold) : Interior(), false, false, from_photon(r), nm, dispersion);
    }

    bool diffuses()
    {
        return true;
    }

    override float glass(Bsdf b)
    {
        return b.glass;
    }

    override bool all_glass(Bsdf b)
    {
        return b.glass >= 0.99 && all(b.layer >= 0.99);
    }

    override BsdfDraw straight_on(Bsdf b, float3 dir, inout float stray)
    {
        return b.straight_on(dir, stray);
    }

    override bool ideal(Bsdf b)
    {
        return b.mirror;
    }

    override float2 slope(PathVertex x, Bsdf b, float3 dir)
    {
        return face_slope(x, b, dir);
    }

    override bool disperses(PathRoot r, uint4* cold, bool inside)
    {
        return layer_disperses(r.scene, l, inside ? load_interior(cold) : Interior());
    }

    override uint section()
    {
        return l.section;
    }

    override BsdfParams params(PathRoot r, PathVertex x, uint4* cold, bool inside, out float exterior)
    {
        Interior interior = inside ? load_interior(cold) : Interior();
        exterior = interior_ior(r.scene, interior.outside(l.section, l.section));
        return walk_params(vertex_params(l, false), false);
    }

    override LayerPast meet(PathRoot r, uint4* cold, bool inside, float3 dir, bool light, BsdfSample s)
    {
        bool crosses = may(MAY_INTERIORS) && crosses_interior(r.scene, l.section);
        LayerPast past;
        // Normals keep the material's front side, which `front` says the path is on.
        past.light = crosses && light && (dot(dir, l.x.surface.geometric_normal) > 0.0) != l.front;
        past.scatter = crosses && (s.lobe & LOBE_TRANSMISSION) != 0;
        past.innermost = MATERIAL_NONE;
        past.medium = InteriorMedium();
        if (past.light || past.scatter)
        {
            Interior interior = this.past(r, cold, inside);
            past.innermost = interior.innermost();
            past.medium = interior_medium(r.scene, past.innermost, interior.point(past.innermost));
        }
        return past;
    }

    override bool cross(PathRoot r, BsdfSample s, uint4* cold, bool inside, LayerPast past)
    {
        if (!past.scatter)
            return inside;
        Interior interior = inside ? load_interior(cold) : Interior();
        uint within = interior.innermost();
        interior.cross(r.scene, l.section, l.front, l.x.surface.medium_point);
        store_interior_medium(cold, interior, past.medium);
        // A dense walk stopped at its cap looks for its way out from where the path entered the
        // interior it walked.
        if (may(MAY_SCATTERING))
        {
            float3 n = l.x.surface.geometric_normal;
            SurfaceOrigin o = vertex_surface_origin(l.x);
            if (l.front)
                store_entered(cold, l.x.surface.position, n, o, MATERIAL_NONE);
            else if (may3(MAY3_PRIORITIES) && interior.count > 0)
            {
                // Out of one body into another that reaches into it, whose outward side there is
                // the first one's inside. Out of one around the medium the path stays in, nothing
                // was entered.
                if (interior.innermost() != within)
                {
                    o.plane = -o.plane;
                    store_entered(cold, l.x.surface.position, -n, o, l.section);
                }
            }
            else
                store_coherent(cold + cold_entered_word(), uint4(NO_ENTRY));
        }
        return interior.count > 0;
    }

    override bool toward_light(bool inside, LayerPast past, inout float3 sigma, out uint medium)
    {
        medium = inside ? PATH_MEDIUM : MATERIAL_NONE;
        if (!past.light)
            return inside;
        medium = past.innermost;
        sigma = past.medium.sigma_t;
        return medium != MATERIAL_NONE;
    }

    // The interiors past the surface, where light comes through it into the vertex's side.
    Interior past(PathRoot r, uint4* cold, bool inside)
    {
        Interior interior = inside ? load_interior(cold) : Interior();
        interior.cross(r.scene, l.section, l.front, l.x.surface.medium_point);
        return interior;
    }

    override uint across(uint4* words)
    {
        if (may2(MAY2_MEDIUM_TEXTURES))
            store_coherent(words + WALK_MEDIUM, asuint(l.x.surface.medium_point));
        return l.section | (l.front ? MANIFOLD_ENTERS : 0u);
    }

    override bool on_face()
    {
        return face;
    }

    override bool behind_solid(PathRoot r)
    {
        return !l.front && crosses_interior(r.scene, l.section);
    }
}

// What the root's mode counts of a path's light.
struct ModeCounts
{
    bool count_nee;
    bool count_bsdf;
    bool one_technique;
    bool cache;
}

ModeCounts mode_counts(PathRoot r)
{
    uint mode = path_mode(r);
    ModeCounts m;
    m.count_nee = mode != PATH_BSDF_ONLY;
    m.count_bsdf = mode != PATH_NEE_ONLY;
    m.one_technique = mode == PATH_NEE_ONLY || mode == PATH_BSDF_ONLY;
    m.cache = may(MAY_CACHE) && (r.cache_flags & CACHE_TERMINATE) != 0 && !m.one_technique && mode != PATH_DIRECT;
    return m;
}

// Whether the light a vertex gathers and its ray meets counts toward the root's mode, at a
// vertex the path reached after `scattered` scatters, past a walk where it `walked`.
public bool path_counted(PathRoot r, uint scattered, bool walked = false)
{
    uint mode = path_mode(r);
    return mode == PATH_DIRECT ? scattered == 0 : mode == PATH_INDIRECT ? scattered > 0 : mode != PATH_SUBSURFACE || walked;
}

extension WalkExitScatter : IVertexScatter
{
    float density(float3 wi)
    {
        return pdf(wi);
    }
}

// The winner of a vertex's light candidates, resampled as they are drawn by the luminance of their
// light times the density the vertex's BSDF draws their direction with: one stays live, and the
// BSDF is evaluated for it alone, and for the directional light the vertex may take beside it.
struct LightPick
{
    // What the vertex's shadow job takes of the winner: where it lies, its radiance, its density
    // in the vertex's mixture, its kind and its light.
    float3 dir;
    float distance;
    float3 radiance;
    float pdf;
    uint kind;
    uint light;
    float3 f;                   // the vertex's BSDF x cos toward it, or what a chain vertex takes of it
    float scatter_pdf;          // the vertex's own density of its direction
    // Its unbiased contribution weight: what stands for one over its density. 0 for no winner.
    float weight;
    // An emissive winner whose radiance is not yet through its side's coat and fuzz
    // (`ResolvedLightSample.view`), and where it lies in its list and cluster.
    bool view;
    uint position;
    uint triangle;
    bool local;                 // the candidates came from a mixture with the local sampler's
    ApartPick apart;
}

// A directional light a vertex takes beside the winner of its other candidates.
struct ApartPick
{
    float3 dir;
    float pdf;                  // the density of `dir` in the vertex's mixture
    uint light;
    float weight;               // as `LightPick.weight`
}

// Draws the light candidates of the vertex at `position` with shading normal `normal`, weighed by
// `b`, where the vertex `estimates`: `candidates` from its pixel's light tile, or where `LOCAL` and
// `local` hold from what its view drew for its pixel's local sampler (`LightPick.local`), then one
// directional light, which wins over them by the chance `directional_chance` gives it. The winner's
// density stays the one BSDF rays weigh against, in which directional lights have their fixed share;
// its weight counts the chance it won by. A vertex that never draws from the local sampler's holds
// none of that. Six sampler dimensions and two per candidate.
// A point in a medium has a zero `normal`. Where `given` names the vertex's first light
// (`FirstLight`), drawn ahead, it is the lone candidate in place of the tile's. `run` and
// `weight_one` say how the vertex weighs the winner, as for `picked_light`. `pick_values` evaluates
// the winner.
// Where `apart` holds, in a tile that the directional light reached in part last frame, that light
// is no rival of the others: they keep their winner, and the vertex takes it as well
// (`LightPick.apart`), by up to twice the chance it would have won by. Its job takes straight light
// alone, as every job does in the launches where `apart` may hold.
// Where `emitters_whole` holds, the vertex takes emissive surfaces by this light alone
// (`NetworkShare.stops`).
LightPick resample_light<let LOCAL : bool, B : ILightDensity>(PathRoot r, B b, float3 position, float3 normal, uint2 pixel, uint candidates, bool estimates, float run, bool weight_one, bool local, inout Sampler rng, FirstLight* given = nullptr, bool apart = false, bool emitters_whole = false)
{
    LightSetGpu* set = r.set;
    LightPick k;
    k.dir = float3(0.0, 0.0, 1.0);
    k.distance = 0.0;
    k.radiance = float3(0.0);
    k.pdf = 0.0;
    k.kind = LIGHT_SAMPLE_ENVIRONMENT;
    k.light = NO_LIGHT;
    k.f = float3(0.0);
    k.scatter_pdf = 0.0;
    k.weight = 0.0;
    k.view = false;
    k.position = 0;
    k.triangle = 0;
    k.local = false;
    ApartPick none = { float3(0.0, 0.0, 1.0), 0.0, NO_LIGHT, 0.0 };
    k.apart = none;
    uint end = rng.dimension + 6 + 2 * candidates;
    NeeVertex v = nee_vertex(set, position, normal, pixel, nullptr);
    if (LOCAL && local)
    {
        v.local = pixel_local_lights(r, pixel);
        k.local = v.local != nullptr;
    }
    if (estimates && !b.specular_only())
    {
        // The tile candidates' picks are evenly spaced from one draw, so that no two take one
        // sample.
        uint pick = rng.next_bits();
        uint stride = 0xffffffffu / candidates;
        uint tiles = v.share < 1.0 ? candidates : 0;
        uint count = tiles + (may(MAY_DIRECTIONAL) && v.share > 0.0 ? 1 : 0);
        // The light the candidates bring on average, by what they are resampled by, and the
        // winner's own.
        float light = 0.0;
        float won = 1.0;
        // Whether the winner's light is not yet through its side's coat (`LightPick.view`), whose
        // job takes that where it is stored and so shares its words with no other.
        bool coated = false;
        bool walks = tracks_may() && path_tracks(r);
        // The winner stays live as the candidate it is, and is drawn once more past the last one.
        uint winner = count;
        uint first = rng.dimension;
        for (uint n = 0; n <= count; n++)
        {
            bool again = n == count;
            if (again && winner == count)
                break;
            uint i = again ? winner : n;
            rng.dimension = first + 2 * i;
            bool directional = may(MAY_DIRECTIONAL) && i == tiles;
            ResolvedLightSample c;
            if (directional)
                c = nee_directional_draw(set, v, rng);
            else
                c = nee_tile_candidate<LOCAL>(set, v, local, pick + i * stride, rng, given);
            if (again)
            {
                k.dir = c.dir;
                k.distance = c.distance;
                k.radiance = c.radiance;
                k.pdf = c.pdf;
                k.kind = c.kind;
                k.light = c.light;
                if (may2(MAY2_COATED_EMITTERS))
                {
                    k.view = c.view;
                    k.position = c.position;
                    k.triangle = c.triangle;
                }
                break;
            }
            float u = rng.next();
            if (!(c.pdf > 0.0) || ((b.no_environment() || environment_by_rays(r)) && c.kind == LIGHT_SAMPLE_ENVIRONMENT) || (b.lamps_alone() && !lamp_kind(c.kind)))
                continue;
            // Resampled without the weight its winner takes, a candidate in a sharp lobe would make any
            // other that wins a rare, very bright sample.
            float density = b.density(c.dir);
            float share = weight_one || (emitters_whole && c.kind == LIGHT_SAMPLE_EMISSIVE) ? density : density * nee_weight(c.kind, run * c.pdf, density);
            // A manifold walk takes its light whole, and may bend a directional light to where the
            // vertex takes it from a direction its scatter never draws.
            if (walks && walks_kind(c.kind))
                share = max(share, directional && path_manifolds(r) ? INV_FOUR_PI : min(density, INV_FOUR_PI));
            float target = luminance_rec2020(c.radiance) * share;
            if (!c.reached)
                target *= UNREACHED_WEIGHT;
            // The candidate's density in the vertex's mixture holds its technique's share, by which
            // neither is drawn here.
            float w = target / c.pdf * (directional ? v.share : (1.0 - v.share) / float(candidates));
            // A first light drawn ahead is the lone candidate, weighed as the draw it won.
            if (given != nullptr && !directional)
                w *= abs(given.scale);
            if (!(w > 0.0) || !isfinite(w))
                continue;
            bool wins;
            if (directional)
            {
                float seen = 0.5;
                bool parts = false;
                if (LOCAL && local && v.local != nullptr)
                {
                    LocalLights* own = own_tile_local_lights(r.local, r.local_columns, r.frame, r.seed, pixel);
                    seen = own.directional_seen;
                    parts = directional_apart() && apart && own.directional_parts != 0 && light > 0.0 && !coated;
                }
                // The tile tells of straight light alone, and solid glass may bring this path the light
                // where something blocks the straight way.
                if (may2(MAY2_MANIFOLDS) && walks && path_manifolds(r) && glass_along(r, position, c.dir))
                    seen = max(seen, 0.5);
                float chance = directional_chance(w, light, seen);
                if (parts)
                {
                    chance = min(2.0 * chance, 1.0);
                    if (u < chance)
                    {
                        ApartPick p = { c.dir, c.pdf, c.light, w / (chance * target) };
                        k.apart = p;
                    }
                    continue;
                }
                wins = u < chance;
                light = wins ? w / chance : light / (1.0 - chance);
            }
            else
            {
                light += w;
                wins = u * light < w;
            }
            if (wins)
            {
                winner = i;
                won = target;
                if (directional_apart() && may2(MAY2_COATED_EMITTERS))
                    coated = c.view;
            }
        }
        k.weight = light / won;
    }
    rng.dimension = end;
    return k;
}

// Evaluates `b` toward the light `k` picked, into `k`, as `chain_value` leaves it for `keep` where
// `chained` holds, and beside it toward the direction `wi` the vertex's scatter drew, where it
// `scatters` other than by a delta lobe, into `f`, `pdf` and `diffuse`, and where `extra` holds,
// toward `extra_dir` into `extra_f` and `extra_pdf`.
void pick_values<B : IVertexScatter>(B b, inout LightPick k, bool chained, float3 keep, bool scatters, float3 wi, out float3 f, out float pdf, out float3 diffuse, bool extra, float3 extra_dir, out float3 extra_f, out float extra_pdf)
{
    f = float3(0.0);
    pdf = 0.0;
    diffuse = float3(0.0);
    extra_f = float3(0.0);
    extra_pdf = 0.0;
    // The extra direction's value, the winner's and the scatter's. A loop evaluates the BSDF at one
    // place in the stage, but holds the three directions and what the first two gave across its
    // turns, which Metal's compiler spills to every thread's stack: there each has its own copy.
    __target_switch
    {
    case metal:
        if (k.weight > 0.0)
        {
            float3 share;
            k.f = b.eval_and_pdf(k.dir, k.scatter_pdf, share);
            if (chained)
                k.f = chain_value(k.f, share, keep);
        }
        if (scatters)
            f = b.eval_and_pdf(wi, pdf, diffuse);
        if (extra)
        {
            float3 share;
            extra_f = b.eval_and_pdf(extra_dir, extra_pdf, share);
        }
        break;
    default:
        for (uint i = extra ? 0 : 1; i < 3; i++)
        {
            // The scatter's turn is the last, and every turn starts from nothing, so no turn holds
            // what the scatter's gives.
            f = float3(0.0);
            pdf = 0.0;
            diffuse = float3(0.0);
            if (i == 0 || (i == 1 ? k.weight > 0.0 : scatters))
                f = b.eval_and_pdf(i == 0 ? extra_dir : i == 1 ? k.dir : wi, pdf, diffuse);
            if (i == 0)
            {
                extra_f = f;
                extra_pdf = pdf;
            }
            else if (i == 1)
            {
                k.f = chained ? chain_value(f, diffuse, keep) : f;
                k.scatter_pdf = pdf;
            }
        }
        break;
    }
}

// Separates the draw of whether a path goes on by the reflections of a surface it leaves to the network
// from its others.
static const uint GLOSS_STREAM = 0x5317E;

// The light a path's vertex takes from its surface, as the stage that runs the vertex knows it:
// a hit's stage made for emitters weighs it against the light pick of the vertex its ray left,
// the first vertex's callable takes the G-buffer's, and every other stage holds none of it.
interface IVertexLight
{
    // What the surface `g` of the vertex, whose BSDF passes `passed` of its emission
    // (`IBsdf.emission_layer`), emits toward the path, whose words are `at` and the first of them
    // `w0`: in nits, for the vertex reached after `scattered`
    // scatters, its path's first where `first` holds. With `whole` the path is of one technique.
    float3 light(PathRoot r, PathWords at, float3 passed, GSurface g, uint2 pixel, uint4 w0, bool first, uint scattered, bool whole);
    // Whether the light of a path past its first vertex is weighed against a light pick.
    bool weighed(PathWords at);
}

// A stage made for surfaces that emit nothing.
struct NoLight : IVertexLight
{
    float3 light(PathRoot r, PathWords at, float3 passed, GSurface g, uint2 pixel, uint4 w0, bool first, uint scattered, bool whole)
    {
        return float3(0.0);
    }

    bool weighed(PathWords at)
    {
        return false;
    }
}

// The G-buffer's surface, which holds its emission pre-exposed.
struct GBufferLight : IVertexLight
{
    float3 light(PathRoot r, PathWords at, float3 passed, GSurface g, uint2 pixel, uint4 w0, bool first, uint scattered, bool whole)
    {
        return passed * g.bsdf.emission / r.view.exposure[r.view.exposure_slot].pre_exposure;
    }

    bool weighed(PathWords at)
    {
        return false;
    }
}

// A ray's hit, with what light sampling draws of its point (`emitter`). A camera ray's vertex
// shows its light whole. A scattered ray's weighs it against the light pick of the vertex the ray
// left, which takes that vertex's density from the path's words: a point the light set never
// draws takes weight 1, as a ray drawn from a delta lobe does and a path of one technique.
struct HitLight : IVertexLight
{
    EmitterHit emitter;
    uint4* cold;
    uint4* chain;

    float3 light(PathRoot r, PathWords at, float3 passed, GSurface g, uint2 pixel, uint4 w0, bool first, uint scattered, bool whole)
    {
        float3 e = passed * g.bsdf.emission;
        float pdf = asfloat(load_coherent(at + 3)).w;
        if (may(MAY_SCATTERING) && pdf == PDF_LIT)
            return float3(0.0);
        if (tracks_may())
            pdf = ray_density(pdf);
        if (first || !(emitter.density > 0.0))
            return e;
        // Past chain vertices the photons own a light light sampling draws.
        if (path_caustics(r))
            e *= load_chain(chain, false).owned();
        if (whole || !(pdf > 0.0))
            return e;
        uint4 w1 = load_coherent(at + 1);
        float run = halves(w1.w).y;
        // A ray ideal windows passed on measures the light from where its vertex left.
        float3 from = asfloat(w0.xyz);
        if (may2(MAY2_THIN_DIELECTRICS) && (w0.w & HOT_WINDOW) != 0)
            from = asfloat(load_coherent(cold + cold_from_word()).xyz);
        float3 toward = emitter.point - from;
        float distance = length(toward);
        float cos_to = distance > 0.0 ? dot(emitter.normal, toward / distance) : 0.0;
        LocalLights* local = nullptr;
        if (may(MAY_LOCAL) && ran_local(run))
            local = pixel_local_lights(r, pixel);
        return e * mis_balance(pdf, abs(run) * nee_emissive_pdf(r.set, local, left_normal(w0.w, w1), emitter, distance, cos_to));
    }

    bool weighed(PathWords at)
    {
        float pdf = asfloat(load_coherent(at + 3)).w;
        return emitter.density > 0.0 && (tracks_may() ? ray_density(pdf) : pdf) > 0.0;
    }
}

// What a view's first vertex leaves to the network of its learned light.
struct NetworkShare
{
    bool stops;     // its path ends past its shadow rays, but where it shines
    bool shines;    // its path traces its reflections (LEARNED_SHINES)
}

// Leaves the first vertex of `slot`'s path, on G-buffer surface `g` of `pixel` with BSDF `b` and the
// path's `throughput` there, to the network of the view's learned light, where it answers for such a
// surface: for none whose light is nearly all reflection, as a metal's, which it would blur.
NetworkShare leave_to_network<B : IBsdf>(PathRoot r, uint slot, uint2 pixel, GSurface g, B b, float3 view, float3 throughput)
{
    NetworkShare share = { false, false };
    LobeAlbedo lobes = b.albedo();
    float3 diffuse = lobes.diffuse + lobes.subsurface * g.bsdf.subsurface_color;
    if (luminance_rec2020(diffuse) < 0.1 * luminance_rec2020(lobes.specular))
        return share;
    share.stops = !learned_whole(r, pixel);
    share.shines = smoothest_lobe(g.bsdf) < LEARNED_SMOOTH;
    // A path that runs again keeps nothing: the pixel's first one did.
    if (replays_paths(r))
        return share;
    LearnedSurface hit;
    hit.position = g.position;
    hit.normal = oct_encode_snorm16(g.normal);
    hit.light = float3(0.0);
    hit.view = oct_encode_snorm16(view);
    hit.through = pack_rgb9e5(throughput);
    hit.diffuse = pack_rgb9e5(diffuse);
    hit.specular = share.shines ? 0 : pack_rgb9e5(lobes.specular);
    hit.state = LEARNED_KEPT | (share.shines ? LEARNED_SHINES : 0) | pack_half(g.bsdf.specular_roughness);
    store_learned(r, pixel, hit);
    // The companions of a path that split past here would add light the network answers for.
    if (path_disperses(r))
        reset_spectral(path_spectral(r, slot), false);
    return share;
}

// The vertex `x` of `slot`'s path, whose hot words are `at`, reached along `dir` by a ray `t` m
// long whose cone there is `cone`, in a medium `M`: the rest of the vertex past its surface, which
// the shader of a plain opaque hit runs and, for a path's first vertex, the callable that takes it
// from the G-buffer. `FIRST` says where the vertex is its path's first: 1 always, the
// callable's, and 2 where a hit's ray may be the camera's, as a lens's and one that looks for
// layers are. The path's state is loaded here, past the surface's evaluation, which holds enough
// of its own. The vertex takes its surface's light through `L` where its stage may emit. A layer's
// vertex says in `exterior` the IOR of the medium its shadow job's ray lies in, which the walls
// it crosses take as their outside: past the layer, or on the side the path's ray left; 0 is the
// path's own.
uint path_vertex<M : IMedium, let FIRST : uint, L : IVertexLight, V : IVertexKind, let LAYER : bool>(PathRoot r, uint slot, PathWords at, PathVertex x, float3 dir, float t, float2 cone, L emits, V on, uint4 input, out float exterior)
{
    exterior = 0.0;
    // A re-run (`PAYLOAD_BENT`) weighs the light of the job the vertex left where a manifold walk
    // bent it, from the words the vertex started with: its scatter alone, toward the light's bent
    // direction.
    bool bent = false;
    if (may2(MAY2_MANIFOLDS))
        bent = input.y == PAYLOAD_BENT;
    // Of the path's words the vertex holds its flags and its throughput. The radiance it adds
    // goes into the path's word at once, and the ray and the shadow job it leaves are written
    // whole, so nothing else of the path is live across the surface's light.
    uint4 w0 = load_coherent(at);
    // A layer keeps what re-runs it where its job walks before its work. An opaque vertex
    // keeps it with its job.
    if (may2(MAY2_MANIFOLDS))
    {
        if (bent)
            w0 = load_coherent(path_manifold(r, slot) + MANIFOLD_BENT_WORD);
        else if (LAYER && path_manifolds(r) && !from_photon(r))
            keep_ray(r, slot, w0, load_coherent(at + 1), input, t, FIRST == 1 ? BENT_FIRST : BENT_HIT);
    }
    uint flags = w0.w;
    // A photon's first vertex is the caster it starts on, which its first ray reaches as the
    // camera's does a camera ray's vertex.
    bool photon = from_photon(r);
    bool first = FIRST == 1 || (FIRST == 2 && (may_any(MAY_LAYERS | MAY_REFERENCE | MAY_BACKGROUND) || photon) && (flags & HOT_CAMERA) != 0);
    // Whether light along the ray counts, as the vertex it left had it.
    bool along = (flags & HOT_COUNTED) != 0;
    bool was_diffuse = (flags & HOT_DIFFUSE) != 0;
    flags &= ~(HOT_RAY | HOT_SHADOW | HOT_SHADOW_FAR | HOT_CAMERA | HOT_MEDIUM | HOT_WINDOW | HOT_ANY_SIDE);
    uint2 pixel = slot_pixel(r, slot);
    float3 throughput = hot_throughput(load_coherent(at + 1));
    if (may2(MAY2_MANIFOLDS))
    {
        if (bent)
            throughput = float3(1.0);
    }
    // A thin lens's path at an opaque surface outside every interior runs on the view's share of
    // pixels, as one that starts on the G-buffer's surface does. One that looks for layers in front
    // of the G-buffer's surface runs on the share its raygen gave it.
    bool lens = may_any(MAY_REFERENCE | MAY_BACKGROUND) && !LAYER && lens_paths(r) && (flags & HOT_INTERIOR) == 0;
    if (FIRST == 2 && first && lens)
    {
        if (!runs_path(r, pixel))
        {
            store_coherent(at, uint4(w0.xyz, flags));
            return 0;
        }
        throughput /= r.pixel_fraction;
    }
    bool walked = may_any(MAY_WALK | MAY_SCATTERING) && (input.x & PAYLOAD_WALKED) != 0;
    // A surface of a stage that may walk shades its subsurface share as diffuse reflection where
    // the vertex walks none of it.
    bool walks = false;
    if (path_walks(LAYER))
    {
        walks = !from_update(r) && !photon && may_walk(r, x.surface, first ? 0 : 1, walked, cone.x);
        x.surface.bsdf = walk_params(x.surface.bsdf, walks);
    }
    GSurface g = x.surface;
    Sampler rng = path_sampler(r, pixel);
    rng.dimension = flags >> HOT_DIMENSION_SHIFT;
    ModeCounts mode = mode_counts(r);
    bool update = from_update(r);
    // A re-run adds no light of the vertex's own, ends in no cache and draws no light.
    bool cache = mode.cache;
    bool count_nee = mode.count_nee;
    if (may2(MAY2_MANIFOLDS))
    {
        if (bent)
        {
            along = false;
            cache = false;
            count_nee = false;
        }
    }
    float3 added = float3(0.0);
    // The interiors the path lies in, which its cold words list with the innermost's extinction.
    uint4* cold = path_cold(r, slot);
    bool inside = may(MAY_INTERIORS) && (flags & HOT_INTERIOR) != 0;
    float3 sigma = inside ? interior_sigma(cold) : float3(0.0);

    // The medium along the ray: an interior's, or the linked medium's, whose camera segment the
    // view composes from the froxels. A march of the linked medium's in-scatter along the ray ran
    // before the hit, from the vertex's first draw (`path_front`).
    rng.next();
    // A walk's step weighed the stretch of the ray inside, a photon's start the way from its light
    // to its first vertex, and the march the linked medium.
    bool weighed = may_any(MAY_SCATTERING | MAY_MEDIUM) && (input.x & PAYLOAD_WEIGHED) != 0;
    if (inside && !(photon && first))
        throughput *= weighed ? float3(1.0) : beer(sigma, inside_length(at, dir, t));
    else if (!first && !weighed)
        throughput *= clear_transmittance<M>(r.scene.medium, asfloat(w0.xyz), dir, t, path_flies(r));
    // A camera ray whose segment the froxels hold took none of the medium of the interiors around
    // the eye, but its vertex lies in them.
    if (may(MAY_INTERIORS) && may(MAY_FROXELS) && (flags & HOT_INTERIOR_HELD) != 0)
    {
        inside = true;
        sigma = interior_sigma(cold);
        flags = (flags | HOT_INTERIOR) & ~HOT_INTERIOR_HELD;
    }
    // A layer is no bounce: its path counts the layers it meets apart, and has scattered nowhere
    // before its first opaque vertex.
    uint scattered = FIRST == 1 ? 0 : (flags >> HOT_DEPTH_SHIFT) & HOT_DEPTH_MASK;
    uint opaque = scattered + (LAYER ? 0 : 1);
    flags = (flags & ~(HOT_DEPTH_MASK << HOT_DEPTH_SHIFT)) | (min(opaque, HOT_DEPTH_MASK) << HOT_DEPTH_SHIFT);
    // Among strands of hair a path goes on past the bounces it has elsewhere, at the skin under them
    // too, where ending in the cache makes fur too bright. A layer it meets on its way out lets it by.
    bool off_strand = !first && left_strand(w0.w);
    bool among_strands = shades_hair(g) || off_strand;
    uint bounces = LAYER || among_strands ? strand_bounces(r) : max_bounces(r);
    bool alive = (g.flags & GBUFFER_UNLIT) == 0 && (first || path_mode(r) != PATH_DIRECT) && carries(throughput);
    // A dispersive layer draws the path's wavelengths where it has none, and prepares its BSDF at
    // the hero's; what the path gathered before goes past the transfer that starts here.
    float nm = 0.0;
    bool split = false;
    if (LAYER && may(MAY_DISPERSION) && !bent && path_disperses(r) && on.disperses(r, cold, inside))
        nm = start_spectral(r, slot, at, pixel, scattered, flags, split);
    LayerDispersion dispersion;
    // The walks this vertex starts bring all of its walk lobe's light.
    V.Shading b = on.prepare(r, x, cold, inside, walks, nm, dispersion);
    if (LAYER && first && path_layer_view(r))
    {
        LobeAlbedo albedo = b.albedo();
        float2 own = float2(luminance_rec2020(albedo.specular + albedo.diffuse), luminance_rec2020(albedo.transmission));
        store_coherent(path_debug(r, slot), uint4(asuint(own), 0, 1));
    }
    // Whether light leaves the surface as a caustic, and what of the light the path finds past
    // chain vertices stays its own: a re-run's as the vertex found it.
    bool chains = may(MAY_CAUSTICS) && surface_chains(r, g, FIRST == 1);
    bool owns = path_caustics(r);
    PathChain chain = new_chain();
    if (owns && !first)
        chain = load_chain(path_chain(r, slot), bent);
    // What of `added` settles at the view's first surface under learned light: an emitter that surface
    // draws in its light picks too, by which alone a path that ends there takes it.
    float3 settles = float3(0.0);
    if (may(MAY_EMITTER) && along && (first || mode.count_bsdf) && any(g.bsdf.emission > 0.0))
    {
        float3 found = throughput * emits.light(r, at, b.emission_layer(), g, pixel, w0, first, scattered, mode.one_technique);
        added += found;
        if (FIRST != 1 && !LAYER && scattered == 1 && notes_learned(r) && emits.weighed(at) && (!may(MAY_LAYERS) || (w0.w & HOT_WINDOW) != 0 || met_layers(cold) == 0) && (learned_state(r, pixel) & (LEARNED_SETTLED | LEARNED_SHINES)) == LEARNED_SETTLED)
            settles = path_disperses(r) ? found * load_transfer(path_spectral(r, slot)) : found;
    }

    // The cache holds the light a vertex scatters by its albedo: a path ends in it past its first
    // vertex where its ray was diffuse or its footprint has outgrown the cell, at a surface that
    // scatters mostly through broad lobes (`cache_takes`).
    float3 u_cell = rng.next4().xyz;
    // Past the root's dielectric depth a path goes straight on through a layer's share of glass,
    // every wavelength alike: ending it there would lose what rough glass reflects inside many
    // times. A ray meets finitely many layers, so it still ends. For the rest of the layer it takes
    // the cache's light there. A photon ends: an estimate may own its light, which only the track
    // of its refractions tells.
    bool straight_on = false;
    if (may(MAY_LAYERS) && LAYER && alive)
    {
        if (!bent)
        {
            uint layers = met_layers(cold) + 1;
            store_met_layers(cold, layers);
            uint depth = r.dielectric_depth;
            // A ray that went straight on within a walk's reach does so at the next face too, whatever
            // the face is made of: the walk takes the lights past it.
            if (scattered > 0 && cone.y >= BLURRED_SPREAD && !thin_walled(g) && !photon && !path_reference(r)
                && (on.all_glass(b) || walked_ray(asfloat(load_coherent(at + 3)).w)))
                depth = min(depth, BLURRED_DIELECTRIC_DEPTH);
            if (layers > depth && !first)
            {
                straight_on = !photon && on.glass(b) > 0.0;
                split = split && !straight_on;
                if (cache && along && on.glass(b) < 1.0)
                {
                    uint medium = may(MAY_SCATTERING) && inside ? load_interior(cold).innermost() : MATERIAL_NONE;
                    float3 taken = throughput * (1.0 - on.glass(b)) * interior_ambient(r, g.position, medium, dir, rng);
                    flags |= take_cell(r, slot, taken, added);
                }
                alive = straight_on;
            }
        }
    }
    // A view path ends at the first strand it meets straight off another, in the cells update paths
    // fill from such strands (`cache_deep_normal`), and goes on where they have yet to settle. It may
    // then end in one at a later strand, whose light is a little off, for the few frames that takes.
    bool deep = shades_hair(g) && off_strand;
    if (alive && cache && !first && !LAYER && (!UNIFORM_REORDER || input.y != PAYLOAD_MISSED))
    {
        // A cell holds its voxel's mean light, which a ray no longer than a few of its edges can
        // end short of: the near part of a voxel sees a corner's occlusion or a contact shadow the
        // mean leaves out, whatever surface the ray meets, so such a path goes on, as it does from a
        // cell of too few samples. The last bounce ends in the cache regardless, since no ray past
        // it finds the light another way.
        bool last = opaque >= bounces + 2;
        bool ends_deep = deep && !update && !last;
        float3 cell_normal = ends_deep ? cache_deep_normal(dir) : cache_normal(g);
        CacheCell cell = cache_cell(r.cache, r.scene, g.position, cell_normal, u_cell, true);
        // A path that comes out of hair past the bounces it has elsewhere ends in any cell, one it
        // fed too: otherwise it would lose the light of all its scatters there.
        bool past = may2(MAY2_HAIR) && last && opaque > max_bounces(r) + 2;
        // The longest edge of a cell this path may end in.
        float widest = t / CACHE_MIN_RAY_CELLS;
        if (!update && !was_diffuse)
            widest = min(widest, cone.x);
        bool apart = widest > cell.size;
        // Whether the path goes on where those of its block's other pixels, which feed no cell, end.
        bool alone = false;
        bool ends;
        uint3 fed = uint3(0);
        if (update)
        {
            // An update path also skips the cell it last added to, whose light would feed on itself.
            if (!past)
                fed = load_coherent(path_record(r, slot) + UPDATE_CELL_AT).xyz;
            ends = scattered >= 2 && (last || (apart && cache_takes(b))) && !cache_key_over(cell.key, fed);
        }
        else
        {
            // A cell holds its voxel's mean light, not how a walk spreads light below the surface: a
            // vertex that may walk goes on.
            ends = last || ends_deep || (!walks && apart && cache_takes(b));
            if (ends_deep)
                widest = positive_infinity();
            if (FIRST != 1 && ends && !past && !ends_deep && sparse_paths(r))
            {
                ends = sparse_may_end(r, slot, flags, opaque, last, cell.key, fed);
                alone = !ends && walks_for_block(r);
            }
        }
        float3 cached;
        if ((ends || alone) && cache_lookup(r.cache, r.scene, cell, g.position, cell_normal, rng, cached, last, widest, fed))
        {
            if (alone)
                walk_alone(r, slot);
            else
            {
                // The cached light is what this vertex would have scattered, not light its ray met,
                // which `along` counts.
                float3 taken = path_counted(r, scattered, walked) ? throughput * b.mean_albedo(g.bsdf) * cached : float3(0.0);
                flags |= take_cell(r, slot, taken, added);
                alive = false;
            }
        }
    }
    // The last bounce's hit scatters nothing the path estimates.
    alive = alive && opaque <= bounces + 1;
    // Hair, a surface whose light a walk carries on and one behind the layers of a frost pass's pixel
    // take whole paths.
    NetworkShare network = { false, false };
    if (FIRST == 1 && !LAYER && !class_has(CLASS_HAIR) && alive && !bent && !walks && learned_light(r) && !shades_hair(g) && !(frost_pass(r) && pixel_traced(r, pixel)))
        network = leave_to_network(r, slot, pixel, g, b, x.view, throughput);
    bool emitters_whole = network.stops && !network.shines;
    if (UNIFORM_REORDER && !may(MAY_GO_ON) && alive)
        return PAYLOAD_GOES_PAST;
    if (any(added != 0.0))
    {
        float4 gathered = asfloat(load_coherent(at + 3));
        store_coherent(at + 3, asuint(float4(gathered.xyz + added, gathered.w)));
        if (any(settles != 0.0))
            store_learned_light(r, pixel, load_learned_light(r, pixel) + settles);
    }
    if (!alive || (UNIFORM_REORDER && !may(MAY_GO_ON)))
    {
        store_coherent(at, uint4(0, 0, 0, hot_flags(flags, rng.dimension)));
        return 0;
    }
    // The cache holds the light of opaque surfaces: a layer's vertex adds to no cell.
    if (update && !LAYER)
    {
        float3 albedo = b.mean_albedo(g.bsdf);
        UpdateVertex v = { g.position, cache_normal_encode(deep ? cache_deep_normal(dir) : cache_normal(g)), albedo * throughput, pack_rgb9e5(albedo) };
        uint4* record = path_record(r, slot) + UPDATE_VERTEX_AT;
        store_coherent(record, uint4(asuint(v.position), v.normal));
        store_coherent(record + 1, uint4(asuint(v.weight), v.albedo));
        if (may(MAY_SCATTERING))
            store_coherent(record + 2, uint4(UPDATE_AT_SURFACE, 0, 0, 0));
        flags |= HOT_ARRIVED;
    }
    // Under sparse paths a view path feeds the cell what it gathers from here on, as an update
    // path's vertex would (`sparse_feed`). That is all of the light the surface scatters: what its
    // walk carries in from elsewhere below it, which an update path takes as diffuse reflection
    // where it stands, and past the path's first vertex what the particles its ray meets add and
    // block, which an update path's ray misses. A re-run has the feed its vertex recorded.
    if (may2(MAY2_SPARSE_PATHS) && !LAYER && !update && !photon && !bent && (flags & HOT_ARRIVED) != 0)
    {
        // A path that is not its block's full one feeds from its first bounce's hit alone.
        bool full = FIRST == 1 || full_launch(r);
        if (!full)
            flags &= ~HOT_ARRIVED;
        float3 albedo = b.mean_albedo(g.bsdf);
        float3 weight = albedo * throughput;
        if ((!full || opaque <= SPARSE_FEEDS) && all(weight < 65504.0) && any(weight > 0.0) && !any(weight > 0.0 && weight < SPARSE_FEED_FLOOR))
        {
            uint2 key;
            uint word = pack_half(weight.z) | SPARSE_FEED_SET;
            if (FIRST == 1)
            {
                key = uint2(cache_normal_encode(cache_normal(g)), 0);
                word |= SPARSE_FEED_GBUFFER;
            }
            else
            {
                CacheCell cell = cache_cell(r.cache, r.scene, g.position, cache_normal(g), float3(0.5, 0.5, u_cell.z), false);
                key = cell.key;
                word |= cell.carry << SPARSE_FEED_CARRY_SHIFT;
            }
            float3 before = asfloat(load_coherent(at + 3).xyz);
            uint4* feed = sparse_feed_words(r, slot, opaque, full);
            store_coherent(feed, uint4(key, pack_rgb9e5(albedo), pack_half2x16(weight.xy)));
            store_coherent(feed + 1, uint4(asuint(before), word));
        }
    }
    // A photon's light counts toward nothing: it deposits.
    bool counted = !photon && path_counted(r, scattered, walked);
    flags = counted ? flags | HOT_COUNTED : flags & ~HOT_COUNTED;
    // A photon deposits where it meets a surface with diffuse albedo past a chain vertex, which
    // its first vertex is unless an ideal window passes it straight on, as its shadow job's lane
    // of the light id counts; the raygen deposits it.
    uint photon_chains = 0;
    if (photon)
    {
        photon_chains = load_coherent(at + 2).w;
        if (photon_chains > 0 && any(photon_albedo(b) > 0.0))
            flags |= leave_deposit(r, slot, at, x, throughput, any_side_nee_at(inside, LAYER), two_sided_nee(g, inside), rng);
    }
    // What the vertex hands the gather of the caustic photons' grid. A view of the direct light
    // alone gathers nothing, but where the vertex's job walks its gather still draws the point the
    // job's ownership takes (`path_gather`), as in a view of all the light. The reference's map
    // reads no cell to draw one in. A vertex the path goes straight on at scatters no light.
    bool holds = on.diffuses() && owns && !bent && !straight_on && caustics_hold_light(r.caustics);
    bool reads = holds && counted;
    bool gathers = holds && path_gathered(r, counted);
    bool places = may2(MAY2_MANIFOLDS) && reads && !gathers && !maps_photons(r.caustics) && path_manifolds(r);
    if (gathers || places)
    {
        GatherCall gather = gather_call(x, b.diffuse_reflection(), thin_walled(g) ? b.diffuse_transmission() : float3(0.0), throughput, gathers ? cone.x : -cone.x, rng);
        // The reference's map evaluates the vertex's BSDF per photon, in a callable of its own.
        if (maps_photons(r.caustics))
        {
            gathers = false;
            float exterior;
            BsdfParams p = on.params(r, x, cold, inside, exterior);
            call_map_gather(map_gather_call(gather, p, x, exterior, false, thin_walled(g), throughput));
        }
        // A vertex without diffuse lobes reads no cell.
        else if (!any(asfloat(gather.front.xyz) > 0.0) && !any(asfloat(gather.back.xyz) > 0.0))
            gathers = places = false;
        // Stored before the light pick, which would hold it in registers.
        else
            store_gather(r, slot, gather);
    }

    // One light, resampled from the vertex's candidates, as a pending shadow job, and a directional
    // one beside it as a second (`directional_apart`). A chain vertex
    // on a solid's back sees lights from inside it, which BSDF rays carry, and one the path goes
    // straight on at scatters none.
    bool bending = any_side_nee(r, inside, LAYER);
    bool any_side = bending || two_sided_nee(g, inside);
    float3 facing = vertex_facing(x, b);
    bool passes = passes_light(g);
    float3 nee_normal = any_side ? float3(0.0) : vertex_nee_normal(x, facing);
    float run = straight_on || (chains && on.behind_solid(r)) ? 0.0 : nee_probability(r.set, g, nee_normal);
    float u_run = rng.next();
    // A view's surface vertex on the G-buffer takes the light light reuse resampled for it
    // (`PathRoot.first_lights`), which reads no interiors and no strands of hair.
    FirstLight* given = nullptr;
    if (may(MAY_FIRST_LIGHTS) && FIRST == 1 && !LAYER && !class_has(CLASS_HAIR) && !inside && r.first_lights != nullptr)
        given = r.first_lights + pixel.y * r.width + pixel.x;
    uint candidates = given != nullptr ? 1 : first ? primary_candidates(r) : bounce_candidates(r);
    // A dispersive layer whose companions live adds no direct light: its BSDF differs by
    // wavelength, and its rays reach the lights at full weight.
    bool estimates = count_nee && counted && candidates > 0 && u_run < run && !split;
    // The path's first scattering vertex draws with its pixel's local sampler: on the G-buffer's
    // surface, or in a hit's stage where a camera ray may reach it.
    bool local = may(MAY_LOCAL) && scattered == 0 && (FIRST == 1 || may_any(MAY_LAYERS | MAY_REFERENCE | MAY_BACKGROUND));
    // The scatter's dimensions come before the light's, but its direction is drawn after the
    // candidates, whose loop would hold it.
    Sampler ahead = rng;
    rng.dimension += 2;
    // A second job takes the directional light whole and through the linked medium alone. A chain
    // vertex's is in part the photons', inside an interior its medium's, and in a launch whose jobs
    // walk (`path_manifolds`) it needs the words of a walk. Light through a strand of hair leaves
    // from its far side, and the second job's packed offset (`pack_signed9e5`) rounds an origin that
    // far from the first's to inside the strand, whose own surface then blocks the ray.
    bool weighs_chain = owns && chains;
    bool apart = directional_apart() && FIRST == 1 && !LAYER && !inside && !weighs_chain && !shades_hair(g) && from_view(r) && !path_reference(r) && !path_manifolds(r);
    LightPick k = resample_light<true>(r, b, g.position, nee_normal, pixel, candidates, estimates, run, mode.one_technique, local, rng, given, apart, emitters_whole);
    // The last lane of the scatter's draw says whether a chain vertex's path goes on by its diffuse
    // lobes or as a chain.
    float4 u = ahead.next4();
    float u_roulette = ahead.next();
    // A re-run evaluates its scatter at the bent direction through the same site.
    float stray = 0.0;
    BsdfDraw drawn = straight_on ? on.straight_on(b, dir, stray) : b.draw(u.xyz);
    bool strays = u.x < stray;
    bool evaluates = drawn.drawn && !drawn.delta;
    float3 wi = drawn.wi;
    if (may2(MAY2_MANIFOLDS))
    {
        if (bent)
        {
            evaluates = true;
            wi = bent_direction(path_manifold(r, slot));
        }
    }
    float3 scatter_f;
    float scatter_pdf;
    float3 scatter_diffuse;
    bool beside = directional_apart() && k.apart.weight > 0.0;
    float3 beside_f;
    float beside_pdf;
    // At a chain vertex what a light but the environment gives outside its diffuse lobes is the
    // photons' past the path's last vertex that was none.
    pick_values(b, k, weighs_chain && k.kind != LIGHT_SAMPLE_ENVIRONMENT, chain.keep, evaluates, wi, scatter_f, scatter_pdf, scatter_diffuse, beside, k.apart.dir, beside_f, beside_pdf);
    if (may2(MAY2_MANIFOLDS))
    {
        if (bent)
        {
            if (weighs_chain)
                scatter_f = chain_value(scatter_f, scatter_diffuse, chain.keep);
            uint4* kept = path_manifold(r, slot);
            bent_add(r, slot, kept, at, scatter_f, scatter_diffuse, scatters_along(x, facing, passes, wi));
            return 0;
        }
    }
    // The next ray, or the walk that its subsurface lobe starts into the surface, which the path's
    // cold words take for the raygen to run.
    BsdfSample s = b.drawn_sample(drawn, scatter_f, scatter_pdf, scatter_diffuse);
    LayerPast past = on.meet(r, cold, inside, k.dir, k.weight > 0.0, s);
    // The blue of the job's light and its light id share a word with the ray's cone.
    uint job_blue = 0;
    uint job_light = NO_LIGHT;
    uint offset = 0;
    uint4 emitter = uint4(0, 0, NO_LIGHT, 0);
    // A surface takes light only from where its BSDF rays may leave to (`scatters_along`); a
    // directional light its walk bends, from the side the bent direction reaches it on
    // (`bent_add`).
    bool bends = bending && k.kind == LIGHT_SAMPLE_DIRECTIONAL && walks_kind(k.kind);
    bool straight = scatters_along(x, facing, passes, k.dir);
    // A surface a walk crosses that a ray reached which goes on tracked past it leaves its jobs
    // toward lights past it to that ray's track (`face_tracks`).
    bool face_checks = LAYER && tracks_may() && path_tracks(r) && on.on_face() && face_tracks(r, slot, at);
    // What the light through the surfaces of solid glass weighs in the vertex's job.
    float share = may2(MAY2_MANIFOLDS) ? walk_share(r, pixel, rng.dimension) : 0.0;
    // A point light's estimate that owns every chain to it walks by its seeds, from the side the
    // path's ray reached the surface from where its straight way reaches the other, but at a
    // surface a walk crosses whose job a ray tracked to it checks, which estimates nothing.
    bool seeds = false;
    if (may2(MAY2_MANIFOLDS) && k.weight > 0.0 && share > 0.0 && !(past.light && face_checks))
        seeds = seeds_reach(r, k, g.position, vertex_origin(x, straight ? k.dir : x.view));
    if (k.weight > 0.0 && (straight || bends || seeds))
    {
        float3 radiance = k.kind == LIGHT_SAMPLE_DIRECTIONAL ? disc_radiance(r.set, k.light, k.dir) : k.radiance;
        float W = k.weight;
        // A light a manifold walk takes may come through the surfaces of solid glass, which the
        // walk takes the media along. A surface a walk crosses takes none of it through itself
        // where a ray that reached it is tracked from the vertex before, whose estimate owns the
        // chains its walks find: a directional light's other chains are that ray's BSDF rays', and
        // a sphere, point or rect light's this job's, wherever no estimate owns its chain, which
        // its raygen asks (MANIFOLD_JOB_CHECK), whole: rays past the surface take none of it. Where
        // no caustic photons run, a point light's estimate owns every chain to it where it walks
        // (`seeds_chains`).
        bool walks = pick_walks(r, k);
        bool checks = false;
        if (tracks_may())
        {
            if (walks && past.light && face_checks)
            {
                walks = false;
                checks = may(MAY_LOCAL_LIGHTS) && k.kind != LIGHT_SAMPLE_DIRECTIONAL && path_manifolds(r);
                if (!checks)
                    radiance = float3(0.0);
            }
        }
        float mis = mode.one_technique || checks || (emitters_whole && k.kind == LIGHT_SAMPLE_EMISSIVE) ? 1.0 : nee_weight(k.kind, run * k.pdf, k.scatter_pdf);
        // A bent job leaves the surface on the side the path's ray reached it from, and its
        // straight way's light is none where that way reaches the surface from a side it takes no
        // light from.
        float3 origin = vertex_origin(x, bends || !straight ? x.view : k.dir);
        bool far = !isfinite(k.distance);
        float3 e = straight ? throughput * k.f * radiance * (W * mis / run) : float3(0.0);
        // The medium on the light's side of the vertex.
        float3 toward = sigma;
        uint medium;
        bool through = on.toward_light(inside, past, toward, medium);
        e *= medium_toward<M>(r, origin, k, through, toward, walks);
        // The point drawn on the light is the candidate's distance along its direction from the
        // vertex.
        float3 target = far ? k.dir : g.position + k.dir * k.distance;
        // A job outside every interior walks only where its ray meets solid glass (`glass_along`).
        uint walk_light = NO_LIGHT;
        float3 walk_light_weight = walk_weight(k, throughput, radiance, W / run) * share;
        // Where the vertex reads the grid, its gather's point (`path_gather`) may meet glass its own
        // ray misses, within the reach of the cell it reads.
        float pad = 0.0;
        if (may2(MAY2_MANIFOLDS) && walks && !through && (gathers || places))
            pad = cell_reach(r.caustics, r.scene, g.position);
        if (may2(MAY2_MANIFOLDS) && walks && share > 0.0 && (seeds || any((bends || through ? walk_light_weight : e) > 0.0) && (through || glass_along(r, origin, k.dir, pad))))
        {
            walk_light = through ? MANIFOLD_JOB_INSIDE : MANIFOLD_JOB_OUTSIDE;
            // A layer's scatter may cross into the interiors past it, which its cold words then
            // list: its job keeps the vertex's own list, and where its light comes through the
            // surface, how its walk crosses it there (`settle_list`); a job outside every
            // interior lists none.
            uint source = through ? MANIFOLD_LIST_COLD : MANIFOLD_LIST_NONE;
            uint across = 0;
            if (LAYER && through)
            {
                uint4* words = path_manifold(r, slot);
                store_list(words + MANIFOLD_LIST_WORD, inside ? load_interior(cold) : Interior());
                source = MANIFOLD_LIST_JOB;
                if (medium != PATH_MEDIUM)
                {
                    source = MANIFOLD_LIST_PAST;
                    across = on.across(words);
                }
            }
            if (!LAYER)
                keep_ray(r, slot, w0, load_coherent(at + 1), input, t, FIRST == 1 ? BENT_FIRST : BENT_HIT);
            // The probe bends the light across planes facing the normal on the side the light
            // comes from, or for a bent job the side the path's ray reached the surface from. It is
            // the shading normal, about which a photon's check and a ray's bend too (`leave_deposit`,
            // `start_ray_check`).
            float3 toward_side = bends ? x.view : k.dir;
            manifold_job(r, slot, walk_source(k, source), g.position, dot(g.normal, toward_side) < 0.0 ? -g.normal : g.normal, walk_light_weight, across, bends);
        }
        if (LAYER && checks && any(e > 0.0))
        {
            walk_light = MANIFOLD_JOB_CHECK;
            manifold_track(r, slot, at, w0, on.slope(x, b, k.dir), on.section(), dot(x.surface.geometric_normal, k.dir) < 0.0, k.light);
        }
        // A strand of hair reflects most of a light into a few directions, so most shadow rays off
        // one would check light that adds next to nothing. Past a real-time path's first vertex, a
        // light that adds less than a quarter of what it would if the strand scattered evenly has
        // its ray run at a chance of its share of that quarter, and brings its light over that
        // chance. A higher bar saves few more rays and shows as noise, as a chance at the strands
        // the eye sees would, and reference mode keeps its frames free of both. The path's
        // throughput has no part in it: a cell the path feeds takes the vertex's light without it.
        // `u_run` lies below `run` here.
        if (shades_hair(g) && !first && !path_reference(r) && walk_light == NO_LIGHT)
        {
            float even = max_component(b.mean_albedo(g.bsdf)) / (4.0 * PI);
            float chance = min(max_component(k.f) / max(0.25 * even, 1e-6), 1.0);
            e = u_run < run * chance ? e / chance : float3(0.0);
        }
        if (any(e > 0.0) || walk_light != NO_LIGHT)
        {
            // Resolve the light's side before the scatter changes the interior list.
            if (may(MAY_EMISSIVE) && may2(MAY2_COATED_EMITTERS) && k.view)
            {
                if (may(MAY_INTERIORS) && medium == PATH_MEDIUM)
                    medium = innermost_of(load_coherent(cold));
                emitter = uint4(k.triangle, medium, k.light, k.position);
            }
            store_coherent(at + 4, uint4(asuint(origin), asuint(e.x)));
            store_coherent(at + 5, uint4(asuint(target), asuint(e.y)));
            job_blue = asuint(e.z);
            job_light = walk_light;
            if (walk_light == NO_LIGHT && k.kind != LIGHT_SAMPLE_DIRECTIONAL)
            {
                job_light = k.light;
                // `given` is null in every other instance, whose read Apple's compiler refuses.
                if (FIRST == 1 && !LAYER && given != nullptr && given.scale > 0.0 && !left_to_full(r, k, walks, g.position, origin))
                    job_light |= JOB_KEPT_LIGHT;
            }
            else if (walk_light == NO_LIGHT && may(MAY_DIRECTIONAL) && k.local)
                job_light = JOB_FIRST_DIRECTIONAL;
            flags |= HOT_SHADOW | (far ? HOT_SHADOW_FAR : 0);
            // A layer's job may lie past the layer, or where the path's ray leaves for.
            if (LAYER && may(MAY_INTERIORS) && may2(MAY2_THIN_DIELECTRICS))
                exterior = interior_ior(r.scene, medium == PATH_MEDIUM ? innermost_of(load_coherent(cold)) : medium);
        }
    }
    if (beside && scatters_along(x, facing, passes, k.apart.dir))
    {
        float3 origin = vertex_origin(x, k.apart.dir);
        float mis = mode.one_technique ? 1.0 : nee_weight(LIGHT_SAMPLE_DIRECTIONAL, run * k.apart.pdf, beside_pdf);
        float3 e = throughput * beside_f * disc_radiance(r.set, k.apart.light, k.apart.dir) * (k.apart.weight * mis / run);
        e *= medium_transmittance<M>(r.scene.medium, origin, k.apart.dir, positive_infinity());
        if (any(e > 0.0))
        {
            if ((flags & HOT_SHADOW) == 0)
            {
                store_coherent(at + 4, uint4(asuint(origin), asuint(e.x)));
                store_coherent(at + 5, uint4(asuint(k.apart.dir), asuint(e.y)));
                job_blue = asuint(e.z);
                job_light = JOB_FIRST_DIRECTIONAL;
                flags |= HOT_SHADOW | HOT_SHADOW_FAR;
            }
            else
            {
                uint4 w4 = load_coherent(at + 4);
                uint4 w5 = load_coherent(at + 5);
                store_coherent(at + 4, uint4(w4.xyz, pack_rgbe(asfloat(uint3(w4.w, w5.w, job_blue)))));
                store_coherent(at + 5, uint4(w5.xyz, pack_rgbe(e)));
                job_blue = oct_encode_snorm16(k.apart.dir);
                job_light |= JOB_BESIDE_DIRECTIONAL;
                offset = pack_signed9e5(origin - asfloat(w4.xyz));
            }
        }
    }

    uint left = 0;
    bool own_line = false;
    bool goes = s.pdf > 0.0 && scatters_along(x, facing, passes, s.wi);
    // A photon goes on only as a chain, by its lobes that are not diffuse.
    if (photon)
        goes = goes && chains;
    // What the scatter leaves of the light past chain vertices: an ideal window and a walk keep
    // what the path had.
    bool walking = path_walks(LAYER) && walks && (s.lobe & LOBE_VOLUME) != 0;
    bool window = LAYER && may2(MAY2_THIN_DIELECTRICS) && (s.lobe & (LOBE_SPECULAR | LOBE_TRANSMISSION)) == (LOBE_SPECULAR | LOBE_TRANSMISSION) && thin_walled(g) && on.ideal(b);
    PathChain after = chain;
    if (network.stops && network.shines && goes)
    {
        // The draw stands for every lobe: the path goes on by the others' part.
        float3 gloss = max(s.weight - s.diffuse, 0.0);
        float survive = saturate(max_component(gloss) / max(max_component(s.weight), 1e-12));
        network.stops = !(unit_float(pcg3d(uint3(pixel, hash_combine(r.seed ^ GLOSS_STREAM, r.frame))).x) < survive);
        s.weight = gloss / max(survive, 1e-6);
        s.diffuse = float3(0.0);
    }
    goes = goes && !network.stops;
    if (goes)
    {
        float3 factor = s.weight;
        // Where the network answers for what a surface that shines sends by its diffuse lobes, what of the
        // light the path finds from here came by those. The photons take the light past chain vertices
        // from them alone, so there the path goes on by one of the two parts, as at a chain vertex.
        bool parts = FIRST == 1 && network.shines && any(s.diffuse > 0.0);
        float3 matte = parts ? saturate(s.diffuse / max(s.weight, 1e-12)) : float3(0.0);
        if (photon)
            factor = max(s.weight - s.diffuse, 0.0);
        else if (owns && !walking && !window)
        {
            factor = chain_scatter(s, chains || parts, u.w, after);
            matte = float3(after.through ? 0.0 : 1.0);
            after.through = after.through && chains;
        }
        if (parts && !replays_paths(r))
            store_learned_matte(r, pixel, matte);
        throughput *= factor;
        if (opaque > r.roulette_depth && !LAYER)
        {
            float survive = saturate(max_component(throughput));
            goes = u_roulette < survive;
            throughput /= max(survive, 1e-6);
        }
        goes = goes && carries(throughput);
    }
    if (goes)
    {
        // A ray a surface a manifold walk crosses passes on by transmission goes on tracked from the
        // vertex that scattered it before the surfaces (`manifold_track`), whose estimate may own
        // the directional light it meets; a photon tracks the surfaces it crosses from its light,
        // and an ideal window passes its track on as it does its ray, which the walk's shadow rays
        // pass as straight.
        bool tracked = false;
        bool crosses = false;
        float2 slope = float2(0.0);
        if (tracks_may())
        {
            crosses = LAYER && !straight_on && on.on_face() && (s.lobe & LOBE_TRANSMISSION) != 0;
            if (may2(MAY2_MANIFOLDS) && crosses)
                slope = on.slope(x, b, s.wi);
        }
        // A vertex that draws its directional lights with no normal (HOT_ANY_SIDE) leaves the one its
        // job's walk bends the light about, for a track's check (`start_ray_check`).
        uint left_normal = oct_encode_snorm16(any_side ? g.normal : nee_normal);
        if (tracks_may())
        {
            if (may2(MAY2_MANIFOLDS) && photon && !window)
                crosses = photon_track(r, slot, crosses, slope, x.surface.position);
            else if (crosses)
                crosses = tracked = manifold_track(r, slot, at, w0, slope, on.section(), dot(x.surface.geometric_normal, s.wi) < 0.0);
        }
        // The interiors past the vertex.
        if (may(MAY_INTERIORS) && LAYER)
            flags = on.cross(r, s, cold, inside, past) ? flags | HOT_INTERIOR : flags & ~HOT_INTERIOR;
        if (walking)
        {
            store_walk(r, cold, x, s.wi, FIRST == 1, rng);
            left = PAYLOAD_WALKS;
        }
        bool delta = (s.lobe & LOBE_SPECULAR) != 0;
        bool diffuse = (s.lobe & LOBE_DIFFUSE) != 0;
        cone.y += s.spread;
        flags |= HOT_RAY | (any_side ? HOT_ANY_SIDE : 0);
        flags = diffuse ? flags | HOT_DIFFUSE : flags & ~HOT_DIFFUSE;
        uint4 w1 = load_coherent(at + 1);
        float ray_run = ray_run_word(count_nee && !split ? run : 0.0, k.local);
        float ray_pdf = delta ? 0.0 : s.pdf;
        if (tracked)
            ray_pdf = PDF_TRACKED - ray_pdf;
        float4 gathered = asfloat(load_coherent(at + 3));
        if (may(MAY_LAYERS) && tracks_may() && delta && !first && !photon && path_tracks(r))
        {
            bool through = LAYER && on.on_face() && (s.lobe & LOBE_TRANSMISSION) != 0;
            ray_pdf = strays ? PDF_STRAY : ideal_pdf(r, slot, at, gathered.w, ray_pdf, through, straight_on);
        }
        // An ideal window passes the ray on as it reached it, weighed against next-event
        // estimation as the vertex before it left it, which took the lights past the window
        // through it.
        if (window)
        {
            uint kept = HOT_DIFFUSE | HOT_MEDIUM | HOT_COUNTED | HOT_ANY_SIDE;
            flags = (flags & ~kept) | (w0.w & kept) | HOT_WINDOW;
            left_normal = w1.y;
            ray_run = halves(w1.w).y;
            ray_pdf = gathered.w;
            if ((w0.w & HOT_WINDOW) == 0)
                store_coherent(cold + cold_from_word(), uint4(w0.xyz, 0));
        }
        float3 origin = vertex_origin(x, s.wi);
        // A tracked ray or photon leaves the surface it crosses along its own line through the
        // hit, off the surface by as much, so its chain is one a walk can follow: off that line
        // the next surface's normal differs where it curves. A walk starts from the surface.
        own_line = crosses && !walking;
        if (own_line)
            origin = own_line_origin(g.position, g.geometric_normal, origin, s.wi);
        // A ray inside an interior keeps the stretch from the surface to its origin, which the
        // medium covers too.
        if (may(MAY_INTERIORS) && (flags & HOT_INTERIOR) != 0)
        {
            offset = pack_signed9e5(origin - g.position);
        }
        // A ray a surface a walk crosses leaves untracked may start a track at a surface it crosses
        // next, whose checks ask of this vertex: it leaves its origin for that track to know it by,
        // with its geometric normal as its estimate asks it, the side the ray leaves on and
        // whether the ray that reached it checks its jobs past it (TRACK_FACE_*). The vertex's
        // estimate takes the chains that leave it on its light's side, through the surface for a
        // light past it, and one whose jobs past it the ray that reached it checks leaves the ray
        // untracked only on its view's side.
        if (LAYER && path_manifolds(r) && !mode_counts(r).one_technique && on.on_face() && !photon && !tracked && !delta)
        {
            float3 n = g.geometric_normal;
            uint face = (oct_encode_snorm16(n) & ~(TRACK_FACE_FRONT | TRACK_FACE_CHECKS)) | TRACK_FACE_SET;
            face |= (dot(s.wi, n) > 0.0 ? TRACK_FACE_FRONT : 0u) | (face_checks ? TRACK_FACE_CHECKS : 0u);
            store_coherent(path_manifold(r, slot) + MANIFOLD_TRACK_WORD + 2, uint4(asuint(origin), face));
        }
        store_coherent(at, uint4(asuint(origin), hot_flags(flags, rng.dimension)));
        store_coherent(at + 1, uint4(oct_encode_snorm16(s.wi), left_normal, as_halves(throughput.xy), as_halves(float2(throughput.z, ray_run))));
        store_coherent(at + 3, asuint(float4(gathered.xyz, ray_pdf)));
    }
    else
        store_coherent(at, uint4(0, 0, 0, hot_flags(flags, rng.dimension)));
    if (photon)
        job_light = photon_chains + (window ? 0 : 1);
    store_coherent(at + 2, uint4(as_halves(cone), job_blue, offset, job_light));
    if (owns)
        store_chain(path_chain(r, slot), after, chain);
    // Weigh the companions after storing the continuation but before the gather sees the
    // new spectral transfer. A split occurs only at ideal refraction, with zero face slope
    // for all wavelengths, so each companion can take the hero's track.
    uint snapshot = NO_SNAPSHOT;
    if (LAYER && may(MAY_DISPERSION) && goes && split)
    {
        DisperseCall d = disperse_call(r, x, s, dispersion, own_line);
        call_disperse(d);
        snapshot = d.snapshot;
    }
    // A split takes no light pick. Weigh a coated light here so the callable need not
    // keep the BSDF and scatter live. Only a finite, straight shadow can have a coat.
    else if (may(MAY_EMISSIVE) && may2(MAY2_COATED_EMITTERS) && emitter.z != NO_LIGHT)
    {
        float3 weight = emitter_weight(emitter);
        uint4 a = load_coherent(at + 4);
        uint4 b = load_coherent(at + 5);
        uint4 job = load_coherent(at + 2);
        float3 e = asfloat(uint3(a.w, b.w, job.y)) * weight;
        if (any(e > 0.0))
        {
            store_coherent(at + 4, uint4(a.xyz, asuint(e.x)));
            store_coherent(at + 5, uint4(b.xyz, asuint(e.y)));
            job.y = asuint(e.z);
        }
        else
        {
            uint4 hot = load_coherent(at);
            store_coherent(at, uint4(hot.xyz, hot.w & ~HOT_SHADOW));
            job.y = 0;
            job.w = NO_LIGHT;
            exterior = 0.0;
        }
        store_coherent(at + 2, job);
    }
    if (gathers || places && (job_light == MANIFOLD_JOB_INSIDE || job_light == MANIFOLD_JOB_OUTSIDE))
        left |= PAYLOAD_GATHERS;
    if (LAYER && may(MAY_DISPERSION))
        left |= (snapshot + 1) << PAYLOAD_SNAPSHOT_SHIFT;
    return left;
}

// The wavelengths of `slot`'s path in hot words `at`, which a dispersive layer at `pixel` meets:
// those it drew, or drawn now, with every companion live, past which the light the path gathered
// so far is committed as it is. A view path that feeds the world cache (`sparse_feed`) feeds it no
// light of a wavelength: past a cell it feeds it draws none, for which this is 0, and one that
// draws them after `scattered` scatters, before it fed any, feeds none (`flags`).
float start_spectral(PathRoot r, uint slot, PathWords at, uint2 pixel, uint scattered, inout uint flags, out bool companions)
{
    uint4* words = path_spectral(r, slot);
    uint spectral = load_coherent(words + 5).w;
    if ((spectral & SPECTRAL_ON) != 0)
    {
        companions = (spectral & SPECTRAL_PACKET) != 0;
        return wavelength_nm(asfloat(load_coherent(words + 4).w), 0);
    }
    if (sparse_paths(r))
    {
        if ((flags & HOT_ARRIVED) != 0 ? scattered > 0 : sparse_feed_set(sparse_feed_words(r, slot, 1, full_launch(r))))
        {
            companions = false;
            return 0.0;
        }
        flags &= ~HOT_ARRIVED;
    }
    companions = true;
    PathSpectral p;
    p.splits = (spectral & SPECTRAL_SPLITS) != 0;
    p.sample = wavelength_sample(r, pixel);
    p.value = float3x4(float4(1.0), float4(1.0), float4(1.0));
    p.density = float4(1.0);
    Wavelengths w = sample_wavelengths(p.sample);
    p.update(w);
    float4 w3 = asfloat(load_coherent(at + 3));
    p.committed = w3.xyz;
    store_coherent(at + 3, asuint(float4(0.0, 0.0, 0.0, w3.w)));
    store_spectral(words, p);
    return w.nm.x;
}

// The companions share their hero's BSDF parameters before dispersion and its draw.
// A hero that splits gets its snapshot back, else NO_SNAPSHOT.
public struct DisperseCall
{
    BsdfParams p;
    float3 normal;
    LayerDispersion dispersion;
    float3 view;
    uint flags;              // DISPERSE_*
    float3 wi;
    uint component;
    float3 hero_f;
    float hero_pdf;
    float3 geometric;        // the geometric normal
    float3 position;
    uint snapshot;
}

static const uint DISPERSE_DELTA = 1 << 0;
static const uint DISPERSE_ADJOINT = 1 << 1;
static const uint DISPERSE_REFRACTS = 1 << 2;
static const uint DISPERSE_OWN_LINE = 1 << 3;

DisperseCall disperse_call(PathRoot r, PathVertex x, BsdfSample s, LayerDispersion dispersion, bool own_line)
{
    DisperseCall c;
    c.p = walk_params(x.surface.bsdf, false);
    c.normal = x.surface.normal;
    c.dispersion = dispersion;
    c.view = x.view;
    bool delta = (s.lobe & LOBE_SPECULAR) != 0;
    c.flags = (delta ? DISPERSE_DELTA : 0) | (ideal_refraction(s) ? DISPERSE_REFRACTS : 0) | (from_photon(r) ? DISPERSE_ADJOINT : 0);
    c.wi = s.wi;
    c.component = s.component;
    c.hero_f = s.weight * s.pdf;
    c.hero_pdf = s.pdf;
    c.geometric = x.surface.geometric_normal;
    c.position = x.surface.position;
    if (own_line)
        c.flags |= DISPERSE_OWN_LINE;
    c.snapshot = NO_SNAPSHOT;
    return c;
}

void call_disperse(inout DisperseCall c)
{
    call(CALL_DISPERSE, c);
}

// Lists the live `companions` of `slot`'s view path for their launch (`CompanionList`), each
// starting from the hero's `snapshot`, and grows the launches' extents to cover them: false where
// the list has no room for them all.
bool list_companions(PathRoot r, uint slot, uint companions, uint snapshot)
{
    CompanionList* list = r.launch.companions;
    // A full path's hero names its pixel by the view item the companions' launch maps back.
    uint item = r.slice_base + slot;
    if (full_launch(r))
        item = view_item(r, slot_pixel(r, slot));
    uint n = countbits(companions);
    uint at;
    InterlockedAdd(list.count, n, at);
    uint end = at + n;
    if (end > list.capacity)
        return false;
    for (uint l = at / list.slots; l * list.slots < end; l++)
        InterlockedMax(list.extents[l].groups_x, min(end - l * list.slots, list.slots));
    for (uint k = 1; k < WAVELENGTHS; k++)
    {
        if ((companions & (1u << (k - 1))) != 0)
        {
            list.entries[at] = uint2(companion_word(item, at == end - n, n), companion_start(snapshot, k));
            at++;
        }
    }
    return true;
}

// The point a ray in direction `wi` leaves from along its own line through `point` on a surface
// of geometric normal `n`, off the surface by as much as `origin`.
public float3 own_line_origin(float3 point, float3 n, float3 origin, float3 wi)
{
    return point + wi * (dot(origin - point, n) / dot(wi, n));
}

// One word of a path's slot that lives past a split vertex, `word`, kept in its snapshot's `kept`
// where `keep` holds, else restored from it.
void snapshot_word(uint4* word, uint4* kept, bool keep)
{
    if (keep)
        *kept = load_coherent(word);
    else
        store_coherent(word, *kept);
}

// The words of `slot`'s path that live past a split vertex, from hot word `first` on, kept in its
// snapshot `shot` where `keep` holds, else restored from it. Refraction starts a new ray, so
// none of a walk's steps or exit surface survive. Of the manifold words only the track
// lives past the vertex: it estimates no light where it splits, so it leaves no job, which the
// others hold (its walk, its re-run's words and its list), and the next vertex keeps its own
// re-run's words before reading them.
public void copy_snapshot(PathRoot r, uint slot, uint4* shot, uint first, bool keep)
{
    PathWords at = path_hot(r, slot);
    [loop]
    for (uint i = first; i < PATH_HOT_WORDS; i++)
        snapshot_word(at + i, shot + SNAPSHOT_HOT + i, keep);
    if (r.launch.chain != nullptr)
        snapshot_word(path_chain(r, slot), shot + SNAPSHOT_CHAIN, keep);
    if (r.launch.cold != nullptr)
    {
        uint4* cold = path_cold(r, slot);
        [loop]
        for (uint i = 0; i < cold_walk_word(); i++)
            snapshot_word(cold + i, shot + SNAPSHOT_COLD + i, keep);
    }
    if (may2(MAY2_MANIFOLDS) && r.launch.manifold != nullptr)
    {
        uint4* track = path_manifold(r, slot) + MANIFOLD_TRACK_WORD;
        [loop]
        for (uint i = 0; i < MANIFOLD_TRACK_WORDS; i++)
            snapshot_word(track + i, shot + SNAPSHOT_TRACK + i, keep);
    }
}

// The callable that weighs `slot`'s companion wavelengths at the dispersive layer `c` names: each
// live companion's BSDF, prepared as `prepare_vertex` prepares it at the companion's wavelength,
// toward the hero's draw, against the hero's value and density. What the path gathered under the
// transfer so far is committed through it before the transfer changes.
//
// Where the path splits (`PathSpectral.splits`), at an ideal refraction, each companion is weighed
// along its own refraction instead: its value over the hero's, and its density over the hero's by
// the chance of the hero's component at each wavelength, which leaves a companion that reflects
// whole out and keeps the others' sum whole. The hero then goes on alone at the mean density of
// all four, and each live companion goes on from here alone at the same mean, from the hero's
// snapshot, without the light the hero gathered before: the hero's estimate holds that light.
public void path_disperse(PathRoot r, uint slot, inout DisperseCall c)
{
    uint4* words = path_spectral(r, slot);
    PathSpectral p = load_spectral(words);
    // Only a view's raygen starts a path that may split, which it does once at most.
    bool splits = may(MAY_VIEW) && (c.flags & DISPERSE_REFRACTS) != 0 && p.splits;
    Wavelengths w = sample_wavelengths(p.sample);
    float3 directions[3] = { float3(0.0), float3(0.0), float3(0.0) };
    for (uint k = 1; k < WAVELENGTHS; k++)
    {
        if (!(p.density[k] > 0.0))
            continue;
        float nm = w.nm[k];
        Bsdf bk = bsdf_prepare(c.p, c.normal, c.geometric, c.view, c.dispersion.exterior_ior(nm), (c.flags & DISPERSE_ADJOINT) != 0, c.dispersion.factor(nm));
        float pk = 0.0;
        float3 fk;
        float3 wk = c.wi;
        if (splits)
        {
            // A companion whose refraction leaves by the side its geometry does not dies, as
            // the hero's path would end there.
            bk.refraction(wk);
            if (!sides_agree(c.normal, c.geometric, wk))
                wk = float3(0.0);
            directions[k - 1] = wk;
        }
        if ((c.flags & DISPERSE_DELTA) != 0)
            fk = any(wk != 0.0) ? bk.delta_value(c.component, wk, pk) : float3(0.0);
        else
        {
            float3 unused;
            fk = bk.eval_and_pdf(c.wi, pk, unused);
        }
        float3 value = float3(p.value[0][k], p.value[1][k], p.value[2][k]) * select(c.hero_f > 0.0, fk / c.hero_f, float3(0.0));
        p.density[k] *= c.hero_pdf > 0.0 ? pk / c.hero_pdf : 0.0;
        if (!any(value > 0.0) || !(p.density[k] > 0.0) || !all(isfinite(value * p.density[k])))
        {
            value = float3(0.0);
            p.density[k] = 0.0;
        }
        p.value[0][k] = value.x;
        p.value[1][k] = value.y;
        p.value[2][k] = value.z;
    }
    uint companions = 0;
    for (uint k = 1; k < WAVELENGTHS; k++)
        companions |= p.density[k] > 0.0 ? 1u << (k - 1) : 0u;
    float total = dot(p.density, float4(1.0));
    // A hero lists its live companions for their launch, which start from its snapshot past the
    // vertex. Where the snapshots or the list are full it goes on without them, as a path that
    // does not split. The host grows the snapshots to the count of heroes that tried.
    if (splits && companions != 0)
    {
        CompanionList* list = r.launch.companions;
        // A path that runs again does for its hero's rays, whose light then stands for the companions'.
        bool launches = !replays_paths(r);
        uint snapshot = 0;
        if (launches)
        {
            InterlockedAdd(list.snapshot_count, 1u, snapshot);
            launches = snapshot < list.snapshot_capacity && list_companions(r, slot, companions, snapshot);
        }
        // Only the hero contributes when its companions cannot launch.
        if (!launches)
            total = p.density.x;
        else
        {
            uint4* shot = companion_snapshot(list, snapshot);
            shot[SNAPSHOT_SURFACE] = uint4(asuint(c.position), (c.flags & DISPERSE_OWN_LINE) != 0 ? 1u : 0u);
            shot[SNAPSHOT_NORMAL] = uint4(asuint(c.geometric), 0);
            // A full path's companions take the light of manifold walks for the pixels it did.
            uint alone = 0;
            if (walks_for_block(r))
                alone = load_coherent(path_record(r, slot) + FULL_WALKS_AT).w;
            shot[SNAPSHOT_SPECTRAL] = uint4(asuint(p.sample), asuint(total), alone, 0);
            for (uint k = 1; k < WAVELENGTHS; k++)
            {
                if ((companions & (1u << (k - 1))) != 0)
                    shot[SNAPSHOT_COMPANIONS + k - 1] = uint4(oct_encode_snorm16(directions[k - 1]), asuint(float3(p.value[0][k], p.value[1][k], p.value[2][k])));
            }
            c.snapshot = snapshot;
        }
    }
    PathWords at = path_hot(r, slot);
    float4 w3 = asfloat(load_coherent(at + 3));
    p.committed += p.transfer * w3.xyz;
    store_coherent(at + 3, asuint(float4(0.0, 0.0, 0.0, w3.w)));
    if (splits || companions == 0)
    {
        float3 value = float3(p.value[0].x, p.value[1].x, p.value[2].x);
        store_alone(words, p.sample, wavelength_transfer(w.nm.x, w.pdf.x, value), total, p.committed);
    }
    else
    {
        p.update(w);
        store_spectral(words, p);
    }
}

// The value `f` of a chain vertex's BSDF toward a light, whose diffuse lobes give `diffuse` of it,
// that stays a path's whose last vertex that was no chain vertex keeps `keep` past it.
float3 chain_value(float3 f, float3 diffuse, float3 keep)
{
    return diffuse + max(f - diffuse, 0.0) * keep;
}

// What a view path's throughput takes of scatter `s` at a vertex that `chains` or not, and in `c`
// what of the light past chain vertices stays its own from there. A chain vertex's path goes on by
// its diffuse lobes with their share of the value, drawn by `u`, past which that light is the
// photons', or as a chain, keeping what it had; any other vertex keeps the share of its value
// outside its diffuse lobes.
float3 chain_scatter(BsdfSample s, bool chains, float u, inout PathChain c)
{
    float3 chained = max(s.weight - s.diffuse, 0.0);
    if (!chains)
    {
        c.keep = select(s.weight > 0.0, chained / s.weight, float3(0.0));
        c.through = false;
        return s.weight;
    }
    float share = luminance_rec2020(s.diffuse) / max(luminance_rec2020(s.weight), 1e-30);
    if (u < share)
    {
        c.keep = float3(0.0);
        c.through = false;
        return s.diffuse / share;
    }
    c.through = true;
    return chained / (1.0 - share);
}

// Whether a vertex whose own light `counted` gathers the caustic photons' light, which is indirect.
bool path_gathered(PathRoot r, bool counted)
{
    uint mode = path_mode(r);
    return mode == PATH_DIRECT ? false : mode == PATH_INDIRECT ? true : counted;
}

// What a vertex hands the gather of the caustic photons' grid (`path_gather`): where it reads, with
// its geometric normal on the side its path arrives from; what its diffuse lobes give on that side
// and through it, each times the path's throughput there, with its footprint; and the sampler
// dimension the gather draws from.
struct GatherCall
{
    uint4 at;
    uint4 front;
    uint4 back;
}

// The gather at vertex `x`, whose diffuse lobes give `front` and `back`, on a path of `throughput`
// whose footprint there is `width` m wide, negated where it adds nothing to the path. It takes ten
// sampler dimensions of `rng`.
GatherCall gather_call(PathVertex x, float3 front, float3 back, float3 throughput, float width, inout Sampler rng)
{
    GSurface g = x.surface;
    float3 n = dot(g.geometric_normal, x.view) < 0.0 ? -g.geometric_normal : g.geometric_normal;
    GatherCall c;
    c.at = uint4(asuint(g.position), oct_encode_snorm16(n));
    c.front = uint4(asuint(throughput * front), asuint(width));
    c.back = uint4(asuint(throughput * back), rng.dimension);
    rng.dimension += 10;
    return c;
}

// The first of a path's gather words, past its chain word.
static const uint PATH_GATHER_WORD = 1;

void store_gather(PathRoot r, uint slot, GatherCall c)
{
    uint4* words = path_chain(r, slot) + PATH_GATHER_WORD;
    store_coherent(words, c.at);
    store_coherent(words + 1, c.front);
    store_coherent(words + 2, c.back);
}

// The gather's callable for `slot`'s path: the grid's irradiance at the vertex its gather words
// name by its diffuse lobes (`grid_gather`), into the path's radiance unless its width is negated.
// Where the vertex's job walks, the photons its read takes were each left to an estimate or not
// where they deposited, across the cell it read: the job's estimate takes the light its chains
// bring through the diffuse lobes where it would own them at a point of that cell, which the gather
// draws on the side the job leaves from, as its photons may land there (`cell_point`), and leaves
// in the walk's start word beside GATHER_POINT, with the job's ray's offset off the surface, for
// `trace_shadow`.
public void path_gather(PathRoot r, uint slot)
{
    uint4* words = path_chain(r, slot) + PATH_GATHER_WORD;
    GatherCall c = { load_coherent(words), load_coherent(words + 1), load_coherent(words + 2) };
    Sampler rng = path_sampler(r, slot_pixel(r, slot));
    rng.dimension = c.back.w;
    float4 u = rng.next4();
    float4 u_back = rng.next4();
    float2 v = rng.next2();
    float3 p = asfloat(c.at.xyz);
    float3 n = oct_decode_snorm16(c.at.w);
    PathWords at = path_hot(r, slot);
    bool places = false;
    float3 origin = float3(0.0);
    if (may2(MAY2_MANIFOLDS) && path_manifolds(r))
    {
        uint job = load_coherent(at + 2).w;
        places = job == MANIFOLD_JOB_INSIDE || job == MANIFOLD_JOB_OUTSIDE;
        origin = asfloat(load_coherent(at + 4).xyz);
    }
    GridRead read;
    float width = asfloat(c.front.w);
    float3 e = grid_gather(r.caustics, r.scene, p, n, asfloat(c.front.xyz), asfloat(c.back.xyz), abs(width), u, u_back, dot(origin - p, n) < 0.0 ? 1 : 0, read);
    if ((c.front.w & 0x80000000u) == 0)
        add_radiance(at, e);
    if (places && read.size > 0.0)
        store_coherent(path_manifold(r, slot) + WALK_START, uint4(asuint(cell_point(read, v) + (origin - p)), GATHER_POINT));
}

// What a vertex hands the gather of the reference's map of caustic photons (`path_map_gather`):
// the parameters its BSDF was prepared from, with the IOR outside it, and what the grid's gather
// takes (`GatherCall`) but the albedos, which the BSDF gives per photon: of a thin wall from both
// sides; or where a subsurface walk leaves, the exit lobe of those parameters.
public struct MapGatherCall
{
    BsdfParams p;
    float3 normal;           // the shading normal
    float exterior;
    float3 view;
    uint flags;              // MAP_GATHER_*
    float3 throughput;
    uint4 at;
}

static const uint MAP_GATHER_THIN = 1 << 0;
static const uint MAP_GATHER_EXIT = 1 << 1;

// The map's gather of the vertex `x` of grid gather `c`, whose BSDF was prepared from `p` in a
// medium of IOR `exterior`, where a walk leaves where `exit`, of a thin wall where `thin`, on a
// path of `throughput` there.
MapGatherCall map_gather_call(GatherCall c, BsdfParams p, PathVertex x, float exterior, bool exit, bool thin, float3 throughput)
{
    MapGatherCall m;
    m.p = p;
    m.normal = x.surface.normal;
    m.exterior = exterior;
    m.view = x.view;
    m.flags = (thin ? MAP_GATHER_THIN : 0) | (exit ? MAP_GATHER_EXIT : 0);
    m.throughput = throughput;
    m.at = c.at;
    return m;
}

void call_map_gather(MapGatherCall c)
{
    call(CALL_MAP_GATHER, c);
}

// What the reference's map gives a receiver by its diffuse lobes toward each photon: a surface's
// BSDF's, or where a walk leaves its exit lobe's.
struct MapReceiver : IPhotonReceiver
{
    Bsdf b;
    float3 n;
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

// The map's gather's callable for `slot`'s path: the photons within the map's radius of the vertex
// `c` names, by its diffuse lobes toward each (`map_radiance`), times its throughput, into the
// path's radiance.
public void path_map_gather(PathRoot r, uint slot, MapGatherCall c)
{
    bool exit = (c.flags & MAP_GATHER_EXIT) != 0;
    float3 ng = oct_decode_snorm16(c.at.w);
    MapReceiver receiver = { bsdf_prepare(c.p, c.normal, ng, c.view, c.exterior), c.normal, exit, { c.p, c.normal } };
    float3 e = map_radiance(r.caustics, asfloat(c.at.xyz), ng, (c.flags & MAP_GATHER_THIN) != 0, receiver);
    add_radiance(path_hot(r, slot), c.throughput * e);
}

// Adds `e` to the radiance in hot words `at`.
void add_radiance(PathWords at, float3 e)
{
    float4 w3 = asfloat(load_coherent(at + 3));
    store_coherent(at + 3, asuint(float4(w3.xyz + e, w3.w)));
}

// Leaves in `slot`'s photon's hot words `at` its deposit at vertex `x`, where it arrives with
// `throughput` of its flux, for its raygen to deposit (`HOT_ARRIVED`, which it returns): where, the
// geometric normal on the side it arrives from, the direction toward where it came from and the
// sampler dimension the deposit draws from, four of `rng`'s. Where it crossed the surfaces of solid
// glass from its directional light, its manifold words take where the walk that asks whether an
// estimate takes that light leaves the vertex (`start_photon_check`). The view's estimate there
// draws its directional lights with no normal where it `bending` (`any_side_nee`) or `two_sided`
// (`two_sided_nee`), and only the first bends them.
uint leave_deposit(PathRoot r, uint slot, PathWords at, PathVertex x, float3 throughput, bool bending, bool two_sided, inout Sampler rng)
{
    GSurface g = x.surface;
    float3 n = dot(g.geometric_normal, x.view) < 0.0 ? -g.geometric_normal : g.geometric_normal;
    store_coherent(at + 4, uint4(asuint(g.position), oct_encode_snorm16(n)));
    store_coherent(at + 5, uint4(as_halves(throughput.xy), as_halves(float2(throughput.z, 0.0)), oct_encode_snorm16(x.view), rng.dimension));
    rng.dimension += 4;
    if (may2(MAY2_MANIFOLDS))
    {
        // The walk from here toward the light crosses the photon's surfaces the other way round,
        // from the list the photon arrived in, and finds the photon's own chain where it converges on
        // the direction the photon came from (MANIFOLD_OWNS), which with the surfaces' count the
        // through word keeps. The vertex leaves what the walks' stage cannot find of it
        // (`start_photon_check`).
        uint4* words = path_manifold(r, slot);
        uint4* track = words + MANIFOLD_TRACK_WORD;
        uint4 last = load_coherent(track + 2);
        uint crossed = last.w == TRACK_PHOTON ? track_crossed(load_coherent(track + 1)) : 0;
        // An estimate there takes no light from a side its shading and geometric normals disagree
        // on, nor any where it runs no next-event estimation.
        float run = nee_probability(r.set, g, bending || two_sided ? float3(0.0) : g.normal);
        if (!sides_agree(g.normal, g.geometric_normal, x.view) || !(run > 0.0))
            crossed = 0;
        if (crossed > 0)
        {
            // Toward a light's direction, or toward the point it left a light from.
            uint4 light = load_coherent(track);
            bool point = may(MAY_LOCAL_LIGHTS) && light.w != 0;
            float3 toward = point ? normalize(asfloat(light.xyz) - g.position) : asfloat(light.xyz);
            store_coherent(words + WALK_START, uint4(asuint(vertex_origin(x, toward)), WALK_PROBE | (point ? WALK_POINT_TARGET : 0)));
            store_coherent(words + MANIFOLD_FROM_WORD, uint4(asuint(g.position), MANIFOLD_LIST_COLD | (light.w << MANIFOLD_LIGHT_SHIFT)));
            // An estimate that bends its directional lights bends them across planes facing the
            // normal on the side the path reached it from, which a photon that lights it arrives
            // on; any other, on the light's side.
            float3 n = bending && dot(g.normal, x.view) < 0.0 ? -g.normal : g.normal;
            store_coherent(words + WALK_DIR, uint4(asuint(n), asuint(bending ? WALK_MIRRORS : 1.0)));
            store_coherent(words + MANIFOLD_START_NEE, uint4(asuint(run), 0, 0, 0));
        }
        store_coherent(words + MANIFOLD_THROUGH_WORD, uint4(asuint(x.view), crossed));
    }
    return HOT_ARRIVED;
}

// The track of `slot`'s photon past its vertex's scatter, which `crosses` a surface a manifold
// walk crosses by transmission at `slope` (`face_slope`) at `position` or not: a crossing past
// fewer than MANIFOLD_CROSSINGS counts, the first keeping its point, and any other scatter ends it.
// Whether the photon goes on tracked.
bool photon_track(PathRoot r, uint slot, bool crosses, float2 slope, float3 position)
{
    uint4* track = path_manifold(r, slot) + MANIFOLD_TRACK_WORD;
    uint4 c = load_coherent(track + 2);
    if (c.w != TRACK_PHOTON)
        return false;
    uint4 k = load_coherent(track + 1);
    uint crossed = track_crossed(k);
    if (!crosses || crossed == MANIFOLD_CROSSINGS)
    {
        store_coherent(track + 2, uint4(c.xyz, TRACK_NONE));
        return false;
    }
    store_coherent(track + 3, with_lane(load_coherent(track + 3), crossed, as_halves(slope)));
    store_coherent(track + 1, uint4(k.xyz, (k.w & ~(0x7u << TRACK_CROSSED_SHIFT)) | ((crossed + 1) << TRACK_CROSSED_SHIFT)));
    if (crossed == 0)
        store_coherent(track + 2, uint4(asuint(position), TRACK_PHOTON));
    return true;
}

// The deposit's callable for `slot`'s photon, of the entry its vertex left (`leave_deposit`): its
// flux, as its record holds it, times what reached the vertex, in the frame's caustics, the grid or
// the reference's map; its record then says it was seen where the map took it, or where a cell of
// the grid it took had been read the frame before. A photon whose light an estimate at its
// receiver `owned` deposits none: it counts as the grid's frame's arrival (`grid_arrival`), and
// its raygen takes a photon whose every deposit an estimate owned out of its cluster's photons
// started (`count_owned`). Returns the luminance of the flux it brought to such a cell.
public float path_deposit(PathRoot r, uint slot, bool owned)
{
    PathWords at = path_hot(r, slot);
    uint4 a = load_coherent(at + 4);
    uint4 b = load_coherent(at + 5);
    uint4* record = path_record(r, slot);
    uint4 photon = load_coherent(record);
    float3 flux = asfloat(photon.xyz) * float3(halves(b.x), halves(b.y).x);
    // A photon that split by wavelength deposits through its transfer, which can leave every
    // channel negative (a red light at a cyan wavelength); the grid and map sum signed flux.
    if (path_disperses(r))
        flux *= load_transfer(path_spectral(r, slot));
    if (!any(flux != 0.0) || !all(isfinite(flux)))
        return 0.0;
    Sampler rng = path_sampler(r, slot_pixel(r, slot));
    rng.dimension = b.w;
    float4 u = rng.next4();
    CausticsGpu* c = r.caustics;
    float3 position = asfloat(a.xyz);
    float3 n = oct_decode_snorm16(a.w);
    bool seen = true;
    if (may2(MAY2_MANIFOLDS) && owned)
    {
        if (!maps_photons(c))
            grid_arrival(c, n, flux, u);
        return 0.0;
    }
    if (maps_photons(c))
        map_deposit(c, position, n, flux, oct_decode_snorm16(b.z));
    else
        seen = grid_deposit(c, r.scene, position, n, flux, u);
    if (!seen)
        return 0.0;
    store_coherent(record, uint4(photon.xyz, photon.w | PHOTON_SEEN));
    return max(luminance_rec2020(flux), 0.0);
}

// The start's callable of `slot`'s caustic photon, the frame's `r.slice_base + slot`th, from a point
// of a caster (`photon_caster`) and one light seen from it, a light but the environment
// (`photon_lit`). It keeps that one of a directional light and PHOTON_LIGHT_DRAWS others, drawn as a
// point in a medium draws its light candidates, from the light set's tiles at a tile its place in
// the photons' rows picks. Its record takes its flux there, with what the interiors around it and
// the linked medium `M` let through toward the light and an emitter's coat and fuzz, and its caster
// cluster's aim cell. Its hot words take the ray toward its light, which the raygen
// traces first, as a shadow job's words, by origin, reach and direction, and its first ray, which
// reaches the caster's point along the light's direction from `reach` m before it; its cold words
// the interiors around it, and its manifold words its track of the surfaces of solid glass it may
// cross from a light a manifold walk takes. An alpha test's hole and a presence layer are its
// first ray's to meet. `started` takes the photons the frame starts from an m^2 of caster there.
// False for a photon that starts with no flux.
public bool path_photon_start<M : IMedium>(PathRoot r, uint slot, out float reach, out float started)
{
    reach = 0.0;
    started = 0.0;
    uint index = r.slice_base + slot;
    CausticsGpu* g = r.caustics;
    if (index >= photons_started(g) || !(g.source.total > 0.0))
        return false;
    uint2 pixel = item_pixel(r, index);
    Sampler rng = path_sampler(r, pixel);
    PhotonCaster caster;
    if (!photon_caster(r, index, rng, caster))
        return false;
    LightSetGpu* set = r.set;
    NeeVertex v = nee_vertex(set, caster.point, float3(0.0), pixel, nullptr);
    // The tiles know nothing of where the caster lies, so most of the lights they draw send it little.
    // A directional light comes last, and wins by a chance that leaves the others photons where it
    // outshines them but may not reach the caster, as the sun outside a room.
    // Evenly spaced picks from one draw take no sample twice.
    ResolvedLightSample c = ResolvedLightSample();
    float kept = 0.0;
    float light_sum = 0.0;
    uint pick = rng.next_bits();
    uint stride = 0xffffffffu / PHOTON_LIGHT_DRAWS;
    uint tiles = v.share < 1.0 ? PHOTON_LIGHT_DRAWS : 0;
    uint count = tiles + (may(MAY_DIRECTIONAL) && v.share > 0.0 ? 1 : 0);
    [loop]
    for (uint i = 0; i < count; i++)
    {
        bool directional = may(MAY_DIRECTIONAL) && i == tiles;
        ResolvedLightSample drawn = directional ? nee_directional_draw(set, v, rng) : nee_tile_candidate<false>(set, v, false, pick + i * stride, rng);
        float u = rng.next();
        if (!(drawn.pdf > 0.0) || drawn.kind == LIGHT_SAMPLE_ENVIRONMENT)
            continue;
        float target = luminance_rec2020(drawn.radiance) * abs(dot(caster.normal, drawn.dir));
        float w = target / drawn.pdf * (directional ? v.share : (1.0 - v.share) / float(PHOTON_LIGHT_DRAWS));
        if (!(w > 0.0) || !isfinite(w))
            continue;
        float chance = directional ? directional_chance(w, light_sum, 0.5) : w / (light_sum + w);
        bool wins = u < chance;
        light_sum = !directional ? light_sum + w : wins ? w / chance : light_sum / (1.0 - chance);
        if (wins)
        {
            c = drawn;
            kept = target / drawn.pdf;
        }
    }
    if (!(kept > 0.0))
        return false;
    PhotonStart p;
    PhotonRay light;
    if (!photon_lit(r, caster, c, p, light))
        return false;
    started = caster.density * float(photons_started(g));
    p.flux *= light_sum / kept;
    // Its track of the surfaces of solid glass it crosses from a light a manifold walk takes, which
    // its manifold words take before its flux is weighed: the direction toward a directional
    // light, or the point it left a sphere, point or rect light from with that light's id plus 1.
    if (may2(MAY2_MANIFOLDS))
    {
        uint4* track = path_manifold(r, slot) + MANIFOLD_TRACK_WORD;
        bool point = may(MAY_LOCAL_LIGHTS) && !p.directional && walks_kind(c.kind);
        store_coherent(track, point ? uint4(asuint(c.point), c.light + 1) : uint4(asuint(-p.dir), 0));
        store_coherent(track + 1, uint4(0));
        store_coherent(track + 2, uint4(0, 0, 0, (p.directional || point) && path_manifolds(r) ? TRACK_PHOTON : TRACK_NONE));
    }
    PathWords at = path_hot(r, slot);
    float scale;
    float3 flux = p.flux * exp(-straight_depth(r.scene, p.interior, light.t_max, false, scale)) * medium_transmittance<M>(r.scene.medium, light.origin, light.dir, light.t_max, path_flies(r));
    if (may(MAY_EMISSIVE) && may2(MAY2_COATED_EMITTERS) && c.view && any(flux > 0.0))
    {
        LightPick k = {};
        k.light = c.light;
        k.position = c.position;
        k.triangle = c.triangle;
        flux *= emitter_view(at, k, light.origin, c.point, p.interior.innermost());
    }
    if (!any(flux > 0.0) || !all(isfinite(flux)))
        return false;
    store_coherent(path_record(r, slot), uint4(asuint(flux), p.cell));
    uint flags = HOT_RAY | HOT_CAMERA | HOT_SHADOW;
    if (may_any(MAY_LAYERS | MAY_INTERIORS))
    {
        uint4* cold = path_cold(r, slot);
        store_coherent(cold + interior_list_words(), uint4(0));
        store_interior(r.scene, cold, p.interior);
        if (may(MAY_SCATTERING))
            store_coherent(cold + cold_entered_word(), uint4(NO_ENTRY));
        if (may(MAY_INTERIORS) && p.interior.count > 0)
            flags |= HOT_INTERIOR;
    }
    // The first ray starts off the caster on the light's side as far as the light's ray does, or
    // farther where the light grazes it, and ends past it as far again.
    float3 n = caster.normal;
    float s = length(light.origin - p.point) / max(abs(dot(n, p.dir)), 0.05);
    reach = 2.0 * s;
    store_coherent(at, uint4(asuint(p.point - p.dir * s), hot_flags(flags, rng.dimension)));
    store_coherent(at + 1, uint4(oct_encode_snorm16(p.dir), oct_encode_snorm16(n), as_halves(float2(1.0)), as_halves(float2(1.0, 0.0))));
    store_coherent(at + 2, uint4(0));
    store_coherent(at + 3, uint4(0));
    store_coherent(at + 4, uint4(asuint(light.origin), asuint(light.t_max)));
    bool unshadowed = may2(MAY2_UNSHADOWED_LIGHTS) && (c.kind & LIGHT_SAMPLE_UNSHADOWED) != 0;
    store_coherent(at + 5, uint4(asuint(light.dir), unshadowed ? PHOTON_UNSHADOWED : 0));
    if (path_disperses(r))
        reset_spectral(path_spectral(r, slot), false);
    return true;
}

// The draw of a presence layer (`PRESENCE_DRAWN`) the cover of a ray of `pixel`'s path takes at
// context depth `depth`.
public uint cover_draw(PathRoot r, uint2 pixel, uint depth)
{
    return pcg(pcg3d(uint3(pixel, hash_combine(r.seed ^ LAYER_STREAM, r.frame))).x ^ depth);
}

// Whether a directional job outside every interior, whose ray leaves `origin` along unit `dir`,
// may walk: a job walks only where that ray ends at solid glass, so only where it meets the box of
// the instances that may show dielectric-class geometry (`SceneRoot.interior`).
bool glass_along(PathRoot r, float3 origin, float3 dir)
{
    return glass_within(r.scene, origin, dir, positive_infinity());
}

// As above, with the box grown by `pad` m, for a ray that leaves a point within `pad` of `origin`
// along `dir`.
bool glass_along(PathRoot r, float3 origin, float3 dir, float pad)
{
    float2 span;
    return glass_span(r.scene, origin, dir, positive_infinity(), span, pad);
}

// Whether the ray from `origin` along unit `dir` meets that box within `reach`.
bool glass_within(PathRoot r, float3 origin, float3 dir, float reach)
{
    return glass_within(r.scene, origin, dir, reach);
}

// The draw `n` of the seeded walks of an estimate whose walk starts at `from`, keyed on that point
// and `r`'s frame (`seed_bits_of`).
public uint4 seed_bits_at(PathRoot r, float3 from, uint n)
{
    return seed_bits_of(r.frame, r.seed, from, n);
}

// `seed_meets` of a walk toward the point `target` on a light, in `r`'s frame.
public bool seed_meets(PathRoot r, float3 from, float3 origin, float3 target, uint n)
{
    return seed_meets(r.scene, r.frame, r.seed, from, origin, target, true, n);
}

// Whether the estimate of pick `k` from `point`, whose job's ray leaves `origin`, owns every chain
// to its light, as a point light's does where no caustic photons run (`seeds_chains`), and its
// first seed may find one (`seed_meets`): its job walks by its seeds whatever its straight way meets.
bool seeds_reach(PathRoot r, LightPick k, float3 point, float3 origin)
{
    if (!(may(MAY_LOCAL_LIGHTS) && k.kind == LIGHT_SAMPLE_POINT && !from_photon(r) && !path_caustics(r)))
        return false;
    return seed_meets(r, point, origin, point + k.dir * k.distance, 1);
}

// Leaves in manifold words `at` what the walk of a directional job takes of the vertex at `point`,
// of unit shading normal `normal`, zero for a point in a medium: the job's ray starts in the
// interiors `source` says (MANIFOLD_LIST_*), the job's own list the caller leaves, and
// its walk's probe leaves along the light bent by the normal (`start_probe`), which the walk's
// direction word holds until its first walk. The light may bend at the vertex, and the words keep
// what weighs it again there: what re-runs the vertex (`keep_ray`), and of the job its light
// before the vertex's scatter, `light`, beside `across`, how a walk from a list past the vertex's
// surface crosses it (MANIFOLD_LIST_PAST). A directional job that may walk leaves them, and most
// never walk, so they are what the walk cannot find elsewhere; the walk finds the IOR of the
// interior it starts in from its list (`settle_list`).
void manifold_job(PathRoot r, uint slot, uint source, float3 point, float3 normal, float3 light, uint across, bool mirrors)
{
    uint4* at = path_manifold(r, slot);
    store_coherent(at + MANIFOLD_FROM_WORD, uint4(asuint(point), source));
    store_coherent(at + MANIFOLD_BENT_WORD + 3, uint4(asuint(light), across));
    store_coherent(at + WALK_START, uint4(0));
    store_coherent(at + WALK_DIR, uint4(asuint(normal), asuint(any(normal != 0.0) ? (mirrors ? WALK_MIRRORS : 1.0) : 0.0)));
}

// What the walk of a job for pick `k` at a vertex of `throughput` weighs by what reaches the
// vertex along its chain, with `radiance` the pick's and `weight` its resampling weight over the
// vertex's chance of running next-event estimation: a directional light's radiance, and for a
// point on a sphere, point or rect light none, since the walk's end gives what the light emits
// along the chain's last leg and the area of the point over the pick's density (`point_end`).
float3 walk_weight(LightPick k, float3 throughput, float3 radiance, float weight)
{
    return throughput * (k.kind == LIGHT_SAMPLE_DIRECTIONAL ? radiance : float3(1.0)) * weight;
}

// The from word's last lane of the walk of a job for pick `k` from the interiors `source` says
// (MANIFOLD_LIST_*): with a sphere, point or rect light's id plus 1 above the list's lanes.
uint walk_source(LightPick k, uint source)
{
    return source | (k.kind != LIGHT_SAMPLE_DIRECTIONAL ? (k.light + 1) << MANIFOLD_LIGHT_SHIFT : 0);
}

// Keeps in `slot`'s manifold words what re-runs a vertex whose job walks (`bent_rerun`): the words
// the vertex started from, `w0` and `w1`, its `input`, the length `t` of the ray that reached it
// and its kind (BENT_*).
void keep_ray(PathRoot r, uint slot, uint4 w0, uint4 w1, uint4 input, float t, uint kind)
{
    uint4* bent = path_manifold(r, slot) + MANIFOLD_BENT_WORD;
    store_coherent(bent, w0);
    store_coherent(bent + 1, input);
    store_coherent(bent + 2, uint4(w1.xy, asuint(t), kind));
}

// The first two words a vertex starts from of its path's hot words `at`, the second in `w1`. A
// re-run (`bent`) starts from those `keep_ray` left in manifold words `walk`, and its throughput
// is 1: the job's light already holds the path's.
uint4 start_words(PathWords at, uint4* walk, bool bent, out uint4 w1)
{
    if (may2(MAY2_MANIFOLDS))
    {
        if (bent)
        {
            uint4* kept = walk + MANIFOLD_BENT_WORD;
            w1 = uint4(load_coherent(kept + 2).xy, as_halves(float2(1.0)), as_halves(float2(1.0)));
            return load_coherent(kept);
        }
    }
    w1 = load_coherent(at + 1);
    return load_coherent(at);
}

// The slopes (`unit_slope`) a job's walk from `point` refracts by at its surfaces, as halves, one
// a lane: a hash of the point and `r`'s frame draws them.
public uint4 job_slopes(PathRoot r, float3 point)
{
    uint4 bits = pcg4d(uint4(asuint(point), hash_combine(r.seed ^ MANIFOLD_STREAM, r.frame)));
    return uint4(job_slope(bits.x), job_slope(bits.y), job_slope(bits.z), job_slope(bits.w));
}

// A slope (`unit_slope`) from the two halves of `bits`, as two halves.
uint job_slope(uint bits)
{
    return as_halves(unit_slope(float2(unit_float(bits & 0xffff0000u), unit_float(bits << 16))));
}

// Separates a manifold walk's slopes from the path's other draws.
static const uint MANIFOLD_STREAM = 0x2c1b3c6d;

// The direction toward the light at the vertex of the bent job whose manifold words are `at`, as
// its walk bent it.
float3 bent_direction(uint4* at)
{
    return asfloat(load_coherent(at + MANIFOLD_BEND_WORD).xyz);
}

// Adds to the path in hot words `hot` the light of its bent job, whose manifold words are `at`,
// which the vertex's scatter gives `f` toward the bent direction, `diffuse` of it by its diffuse
// lobes, where the light comes from a side it takes light from (`sides`): through the walk's
// density at the vertex. The estimate owns the light along its chains, which the rays and photons
// past the surfaces it crosses take none of (`manifold_miss`, `start_photon_check`), so it takes no
// weight against them; where it owns them at the point its gather drew but not at the vertex, or
// the reverse (`trace_shadow`, the light's sign bits), it takes the diffuse share or the rest alone.
void bent_add(PathRoot r, uint slot, uint4* at, PathWords hot, float3 f, float3 diffuse, bool sides)
{
    if (!sides)
        return;
    uint4 word = load_coherent(at + MANIFOLD_BENT_WORD + 3);
    float3 light = abs(asfloat(word.xyz));
    float3 own = (word.x & 0x80000000u) != 0 ? float3(0.0) : diffuse;
    if ((word.y & 0x80000000u) == 0)
        own += f - diffuse;
    float4 through = asfloat(load_coherent(at + MANIFOLD_THROUGH_WORD));
    float4 radiance = asfloat(load_coherent(hot + 3));
    float3 added = light * own * through.xyz * through.w;
    store_coherent(hot + 3, asuint(float4(radiance.xyz + added, radiance.w)));
    float times = add_walked(r, slot, added);
    // A sphere, point or rect light's walk feeds the light back as its shadow job would.
    if (may(MAY_LOCAL_LIGHTS))
    {
        uint id = load_coherent(at + MANIFOLD_FROM_WORD).w >> MANIFOLD_LIGHT_SHIFT;
        if (id != 0)
            path_feedback(r, slot, id - 1, times * luminance_rec2020(added));
    }
}

// The slope (`facet_slope`) about vertex `x`'s shading normal on its material's front side of the
// microfacet normal that refracts its view into `wi` by its BSDF `b`, over the alpha the BSDF's
// microfacets take (`unit_slope`): 0 for a mirror.
float2 face_slope(PathVertex x, Bsdf b, float3 wi)
{
    if (b.mirror)
        return float2(0.0);
    return facet_slope(x.surface.normal, normalize(x.view + b.eta_refraction * wi)) / b.alpha_iso;
}

// The surfaces a manifold walk crosses that the ray of `slot`'s path in hot words `at` is tracked
// past: none where a vertex's scatter drew it, and MANIFOLD_CROSSINGS where nothing tracks it.
uint faces_crossed(PathRoot r, uint slot, PathWords at)
{
    if (mode_counts(r).one_technique)
        return MANIFOLD_CROSSINGS;
    float pdf = asfloat(load_coherent(at + 3)).w;
    if (pdf > 0.0)
        return 0;
    if (!(pdf <= PDF_TRACKED))
        return MANIFOLD_CROSSINGS;
    if (path_manifolds(r))
        return track_crossed(load_coherent(path_manifold(r, slot) + MANIFOLD_TRACK_WORD + 1));
    return apart_crossed(apart_track(r, slot));
}

// Whether the ray of `slot`'s path in hot words `at` that reached a surface a manifold walk
// crosses goes on tracked where the surface passes it on by transmission (`manifold_track`): a
// vertex's scatter drew it, or it is tracked past fewer than MANIFOLD_CROSSINGS surfaces.
bool face_tracks(PathRoot r, uint slot, PathWords at)
{
    return faces_crossed(r, slot, at) < MANIFOLD_CROSSINGS;
}

// Whether an estimate takes the directional, sphere and rect lights past the solid glass that the
// ray of `slot`'s path in hot words `at`, of density word `pdf`, reached by its walks: that of the
// vertex that scattered the ray by a lobe that isn't ideal, or of the one its track starts at,
// where next-event estimation had a chance to run.
bool walks_took(PathRoot r, uint slot, PathWords at, float pdf)
{
    if (mode_counts(r).one_technique)
        return false;
    if ((pdf > 0.0 || pdf < PDF_TRACKED) && halves(load_coherent(at + 1).w).y != 0.0)
        return true;
    if (!(pdf <= PDF_TRACKED))
        return false;
    if (path_manifolds(r))
        return halves(load_coherent(path_manifold(r, slot) + MANIFOLD_TRACK_WORD + 1).w).x != 0.0;
    return (apart_track(r, slot) & APART_NEE) != 0;
}

// The density word of the ray that an ideal scatter of `slot`'s path in hot words `at` leaves by,
// `pdf` unless it keeps what the ray that reached it, of density word `before`, had past a straight way: a walk goes on
// `through` a face that one crosses, as it starts where the path goes `straight_on` there, and a
// stray ray stays one, off a mirror too.
float ideal_pdf(PathRoot r, uint slot, PathWords at, float before, float pdf, bool through, bool straight_on)
{
    if (before == PDF_STRAY)
        return PDF_STRAY;
    // Past a walk's reach the ray meets the lights itself, as one tracked so far does.
    uint faces = MANIFOLD_CROSSINGS;
    if (through)
    {
        if (walked_ray(before))
            faces = uint((PDF_WALKED - before) / PDF_WALKED_FACE);
        else if (straight_on && walks_took(r, slot, at, before))
            faces = faces_crossed(r, slot, at);
    }
    return faces < MANIFOLD_CROSSINGS ? PDF_WALKED - float(faces + 1) * PDF_WALKED_FACE : pdf;
}

// Tracks the ray of `slot`'s path in hot words `at`, whose first word is `w0`, that a surface a
// manifold walk crosses passes on by transmission at `slope` (`face_slope`), the surface of section
// material `material` crossed from its front where `front`: from the vertex that scattered it,
// whose ray, the density it drew the ray at, its normal, its probability of running next-event
// estimation and, where it is a layer on a face a walk crosses that left the ray untracked by a
// lobe that isn't ideal, that layer's face (TRACK_FACE_*; TRACK_NO_FACE for any other), the
// track keeps, or on past fewer than MANIFOLD_CROSSINGS surfaces since
// (`face_tracks`). Its density word then says so (`PDF_TRACKED`). For the vertex's job toward
// light `job` through the surface (MANIFOLD_JOB_CHECK) it leaves the track as the crossing would,
// but for its count and slope, which go in the check word with the light's id, since the vertex's
// scatter may cross the surface too or not. A path that leaves the walks to its view's full paths
// keeps the count alone (`track_apart`).
bool manifold_track(PathRoot r, uint slot, PathWords at, uint4 w0, float2 slope, uint material, bool front, uint job = NO_LIGHT)
{
    if (!face_tracks(r, slot, at))
        return false;
    if (!path_manifolds(r))
    {
        track_apart(at, path_cold(r, slot));
        return true;
    }
    float pdf = asfloat(load_coherent(at + 3)).w;
    uint4* words = path_manifold(r, slot);
    uint4* track = words + MANIFOLD_TRACK_WORD;
    uint4 k;
    if (pdf > 0.0)
    {
        // A ray ideal windows passed on left its vertex from the point the cold words keep.
        float3 origin = asfloat(w0.xyz);
        if (may2(MAY2_THIN_DIELECTRICS) && (w0.w & HOT_WINDOW) != 0)
            origin = asfloat(load_coherent(path_cold(r, slot) + cold_from_word()).xyz);
        uint4 w1 = load_coherent(at + 1);
        bool medium = may_scatter() && (w0.w & HOT_MEDIUM) != 0;
        uint depth = min((w0.w >> HOT_DEPTH_SHIFT) & HOT_DEPTH_MASK, 0x7fu);
        store_coherent(track, uint4(asuint(origin), asuint(pdf)));
        uint4 left = load_coherent(track + 2);
        uint face = all(left.xyz == asuint(origin)) ? left.w : TRACK_NO_FACE;
        k = uint4(w1.x, w1.y, face, (w1.w >> 16) | (medium ? TRACK_MEDIUM : 0u) | (depth << TRACK_DEPTH_SHIFT) | ((w0.w & HOT_ANY_SIDE) != 0 ? TRACK_ANY_SIDE : 0u));
    }
    else
        k = load_coherent(track + 1);
    uint crossed = track_crossed(k);
    bool checked = job != NO_LIGHT;
    if (checked)
        store_coherent(words + MANIFOLD_CHECK_WORD, uint4(as_halves(slope), job, crossed + 1, 0));
    else
    {
        store_coherent(track + 3, with_lane(load_coherent(track + 3), crossed, as_halves(slope)));
        k.w = (k.w & ~(0x7u << TRACK_CROSSED_SHIFT)) | ((crossed + 1) << TRACK_CROSSED_SHIFT);
    }
    store_coherent(track + 4, with_lane(load_coherent(track + 4), crossed, material));
    k.w |= front ? 1u << (TRACK_FRONTS_SHIFT + crossed) : 0u;
    store_coherent(track + 1, k);
    return true;
}

// Stores in a path's cold words `cold` the subsurface walk vertex `x` starts along `wi`, into its
// surface: on the G-buffer's surface where `gbuffer`, else on a hit's. Draws one sampler dimension
// of `rng`, which keys the walk's own sampler.
void store_walk(PathRoot r, uint4* cold, PathVertex x, float3 wi, bool gbuffer, inout Sampler rng)
{
    GSurface g = x.surface;
    // A walk stays on its copy, which a hit names by its instance.
    uint owner = g.instance;
    uint copy;
    if (!gbuffer && hit_copy(r.scene, g.instance, copy))
        owner = copy;
    store_walk_words(cold, walk_from(r, x, g.bsdf, wi, rng), owner);
}

// Stores walk `e`, which has taken no step, in a path's cold words `cold`, with what it stays in,
// `owner`: a copy for a subsurface walk, an interior's material for one through its medium. Its
// sampler goes on from the dimension it reached: an interior's walk drew its first direction.
void store_walk_words(uint4* cold, Walk e, uint owner)
{
    uint4* at = cold + cold_walk_word();
    store_coherent(at, uint4(asuint(e.origin), owner));
    store_coherent(at + 1, asuint(float4(e.volume.extinction, e.volume.anisotropy)));
    store_coherent(at + 2, uint4(asuint(e.volume.albedo), asuint(e.ior)));
    store_coherent(at + 3, uint4(e.rng.seed, oct_encode_snorm16(e.dir), e.rng.dimension, 0));
}

// The walk a path's cold words `cold` hold, as `store_walk_words` left it, with the frame's
// sampler index `frame`, and what it stays in.
public Walk load_walk(uint4* cold, uint frame, out uint owner)
{
    uint4* at = cold + cold_walk_word();
    uint4 a = load_coherent(at);
    float4 b = asfloat(load_coherent(at + 1));
    float4 c = asfloat(load_coherent(at + 2));
    uint4 d = load_coherent(at + 3);
    owner = a.w;
    SubsurfaceVolume volume;
    volume.extinction = b.xyz;
    volume.anisotropy = b.w;
    volume.albedo = c.xyz;
    Sampler rng;
    rng.index = frame;
    rng.seed = d.x;
    rng.dimension = d.z;
    Walk e = walk_start(asfloat(a.xyz), oct_decode_snorm16(d.y), volume, c.w, rng);
    e.step = d.w;
    return e;
}

// What the coat and fuzz of the emitter that light pick `k` drew pass of its light toward a vertex,
// along the shadow ray from `origin` to `target` in the interior of `medium` (MATERIAL_NONE
// outside every interior, PATH_MEDIUM in the path's own): its callable evaluates the emitter's
// surface there. The ray reaches it in the shadow job's words `at`, which the job then takes
// back.
// The linked medium's transmittance from `origin` outside every interior toward light pick `k`.
// The environment's radiance holds the medium of its own, but where the paths fly their rays
// (`path_flies`), a ray that misses flies the stretch to the scene's `near_range` first.
float3 linked_toward<M : IMedium>(PathRoot r, float3 origin, LightPick k)
{
    bool environment = k.kind == LIGHT_SAMPLE_ENVIRONMENT;
    bool flies = path_flies(r);
    if (environment && !flies)
        return float3(1.0);
    return medium_transmittance<M>(r.scene.medium, origin, k.dir, environment ? r.scene.near_range : k.distance, flies);
}

// Whether the light of pick `k` may come through the surfaces of solid glass, which a manifold walk
// takes the media along, in this launch or in that of the view's full paths (`path_tracks`).
bool pick_walks(PathRoot r, LightPick k)
{
    return tracks_may() && walks_kind(k.kind) && path_tracks(r);
}

// Whether the job of a vertex at `point` toward light pick `k`, which `walks` (`pick_walks`), is one
// that a walk takes in the launch of the view's full paths alone (LIGHT_WALKS_APART): what blocks its
// straight way from `origin` then says nothing of the light, so the lights kept for the pixel don't
// hear of it, as they hear of no job that walks. The tile does hear of a directional light
// (JOB_FIRST_DIRECTIONAL): whether it arrives straight is all that the paths of this launch ask.
bool left_to_full(PathRoot r, LightPick k, bool walks, float3 point, float3 origin)
{
    return tracks_may() && walks && !path_manifolds(r) && (seeds_reach(r, k, point, origin) || glass_along(r, origin, k.dir));
}

// The transmittance from `origin` toward light pick `k` of the medium there: `inside` an interior,
// of extinction `sigma`, that interior's, which a shadow ray leaves through no surface of, and else
// the linked medium's, whose transmittance the environment's map holds of its own. A directional
// light that `walks` (`pick_walks`) reaches a point inside an interior by its walk alone.
float3 medium_toward<M : IMedium>(PathRoot r, float3 origin, LightPick k, bool inside, float3 sigma, bool walks)
{
    if (!inside)
        return linked_toward<M>(r, origin, k);
    return walks && far_light(k) ? float3(0.0) : beer(sigma, k.distance);
}

// Whether the job of a vertex at `point` toward light pick `k`, which `walks`, looks for its light
// through the surfaces of solid glass: `weight`, that light unless it is blocked, then takes in what
// it weighs where only some jobs do (`walk_share`). A job outside every interior looks for it only
// where its ray from `origin` meets solid glass, or its seeds may reach the light.
bool job_walks(PathRoot r, LightPick k, uint2 pixel, uint dimension, float3 point, float3 origin, bool inside, inout float3 weight, uint walks = UPDATE_WALKS)
{
    float share = walk_share(r, pixel, dimension, walks);
    if (!(share > 0.0))
        return false;
    bool meets = seeds_reach(r, k, point, origin) || any(weight > 0.0) && (inside || glass_along(r, origin, k.dir));
    weight *= share;
    return meets;
}

float3 emitter_weight(uint4 emitter)
{
    Payload p;
    p.words = emitter;
    call(CALL_EMITTER_VIEW, p);
    return asfloat(p.words.xyz);
}

float3 emitter_view(PathWords at, LightPick k, float3 origin, float3 target, uint medium)
{
    store_coherent(at + 4, uint4(asuint(origin), 0));
    store_coherent(at + 5, uint4(asuint(target), 0));
    return emitter_weight(uint4(k.triangle, medium, k.light, k.position));
}

// The emitter view's callable (`emitter_view`) for `slot`'s path, with its payload's `words`: what
// the coat and fuzz of the surface `S` evaluates there pass toward the vertex, in the medium of the
// interior it lies in, into the first three.
public void path_emitter_view<S : ISurfaces>(PathRoot r, uint slot, inout uint4 words)
{
    PathWords at = path_hot(r, slot);
    uint4 a = load_coherent(at + 4);
    uint4 b = load_coherent(at + 5);
    float3 to = asfloat(b.xyz) - asfloat(a.xyz);
    ResolvedLightSample c = no_candidate();
    c.distance = length(to);
    c.dir = to / c.distance;
    c.kind = LIGHT_SAMPLE_EMISSIVE;
    c.light = words.z;
    c.position = words.w;
    c.triangle = words.x;
    c.view = true;
    c.point = asfloat(b.xyz);
    uint medium = words.y == PATH_MEDIUM ? innermost_of(load_coherent(path_cold(r, slot))) : words.y;
    words.xyz = asuint(emitter_view_layer<S>(r.set, c, interior_ior(r.scene, medium)));
}

// What a vertex's scatter leaves of light pick `k` as the path's shadow job: `e` where its ray from
// `origin`, off the vertex at `point`, in the interior of `medium` or none, reaches the light. The
// job's blue and light id, which share the cone's word, and its flags in `flags`.
void store_job(PathWords at, LightPick k, float3 origin, float3 point, float3 e, uint medium, inout uint flags, out float job_blue, out uint job_light)
{
    job_blue = 0.0;
    job_light = NO_LIGHT;
    bool far = !isfinite(k.distance);
    float3 target = far ? k.dir : point + k.dir * k.distance;
    if (may(MAY_EMISSIVE) && may2(MAY2_COATED_EMITTERS) && k.view && any(e > 0.0))
        e *= emitter_view(at, k, origin, target, medium);
    if (!any(e > 0.0))
        return;
    store_coherent(at + 4, uint4(asuint(origin), asuint(e.x)));
    store_coherent(at + 5, uint4(asuint(target), asuint(e.y)));
    job_blue = e.z;
    job_light = k.kind != LIGHT_SAMPLE_DIRECTIONAL ? k.light : NO_LIGHT;
    flags |= HOT_SHADOW | (far ? HOT_SHADOW_FAR : 0);
}

// Leaves a walking job of pick `k` from `point`, whose ray leaves `origin`, where `store_job` left
// none for want of light along its straight way: a light whose estimate owns every chain to it
// walks by its seeds whatever that way brings (`seeds_reach`).
void walk_job(PathWords at, LightPick k, float3 origin, float3 point, inout uint flags)
{
    if ((flags & HOT_SHADOW) != 0)
        return;
    bool far = !isfinite(k.distance);
    store_coherent(at + 4, uint4(asuint(origin), 0));
    store_coherent(at + 5, uint4(asuint(far ? k.dir : point + k.dir * k.distance), 0));
    flags |= HOT_SHADOW | (far ? HOT_SHADOW_FAR : 0);
}

// The light of pick `k`, which the vertex's scatter weighs by `k.f`, toward a vertex of
// `throughput` that runs next-event estimation with probability `run`, weighed against its scatter
// unless `weight_one`, before the medium toward the light; in `before`, what it is before the
// vertex's scatter and that weight.
float3 picked_light(PathRoot r, LightPick k, float3 throughput, float run, bool weight_one, out float3 before)
{
    float3 radiance = k.kind == LIGHT_SAMPLE_DIRECTIONAL ? disc_radiance(r.set, k.light, k.dir) : k.radiance;
    float W = k.weight;
    float mis = weight_one ? 1.0 : nee_weight(k.kind, run * k.pdf, k.scatter_pdf);
    before = walk_weight(k, throughput, radiance, W / run);
    return throughput * radiance * (W / run) * k.f * mis;
}

// Survival of Russian roulette past the root's roulette depth, at the `opaque`th scatter, by the
// path's `throughput`, which it divides by its chance: false where the path ends.
bool roulette_survives(PathRoot r, uint opaque, float u, inout float3 throughput)
{
    if (opaque <= r.roulette_depth)
        return true;
    float survive = saturate(max_component(throughput));
    throughput /= max(survive, 1e-6);
    return u < survive;
}

// The share of a rough way out's ways in that `rough_way_in` draws evenly over the hemisphere:
// the multiple scattering's transmission reaches past those the visible normals refract.
static const float EVEN_WAYS_IN = 0.1;

// The scatter of a point in a medium: at a scatter in an interior's its phase function, of
// anisotropy `anisotropy`, and in the linked medium `M` (`linked`) that medium's at the point it
// sampled as `point`, reached along `travel`; or where a walk stopped at its cap leaves
// (`capped_exit`), its way out (`InteriorExitScatter`), whose ray takes the
// environment's light where `skip_environment`. One that `walks` the interior's medium takes the
// light of lamps alone, which its walk never meets.
struct MediumScatter<M : IMedium> : IVertexScatter
{
    bool leave;
    bool skip_environment;
    bool walks;
    float anisotropy;
    float3 travel;
    InteriorExitScatter exit;
    bool linked;
    uint64_t data;
    MediumPoint point;

    bool specular_only()
    {
        return false;
    }

    override bool lamps_alone()
    {
        return walks;
    }

    override bool no_environment()
    {
        return skip_environment;
    }

    float density(float3 wi)
    {
        if (leave)
            return exit.pdf(wi);
        if (linked)
            return M.phase_pdf(data, point, dot(travel, wi));
        return hg_phase(anisotropy, dot(travel, wi));
    }

    float3 eval_and_pdf(float3 wi, out float pdf, out float3 diffuse)
    {
        diffuse = float3(0.0);
        if (leave)
            return exit.eval_and_pdf(wi, pdf, diffuse);
        pdf = density(wi);
        if (linked)
            return M.phase(data, point, dot(travel, wi));
        return float3(pdf);
    }
}

// The accumulation reference's free flight of `slot`'s path ray through the linked medium `M`,
// outside every interior, over the first `asfloat(words.x)` m of the ray: a distance drawn by one
// channel's extinction picked uniformly and weighed by the channels' mean density, as
// `scatter_segment` draws one in an interior. A ray that reaches the end takes the share of the
// draw its transmittance leaves out and, where it escapes (`words.z`), leaves from the end, past
// which the environment holds the medium. One that scatters adds the medium's emission there and
// leaves `words` as its vertex's (`MEDIUM_LINKED`), with `words.z` 1.
bool linked_flight<M : IMedium>(PathRoot r, uint slot, inout uint4 words)
{
    PathWords at = path_hot(r, slot);
    uint4 w0 = load_coherent(at);
    uint4 w1 = load_coherent(at + 1);
    float t = asfloat(words.x);
    float3 origin = asfloat(w0.xyz);
    float3 dir = oct_decode_snorm16(w1.x);
    uint64_t data = r.scene.medium;
    Sampler rng = path_sampler(r, slot_pixel(r, slot));
    rng.dimension = w0.w >> HOT_DIMENSION_SHIFT;
    float u = rng.next();
    uint channel = min(uint(rng.next() * 3.0), 2u);
    float3 tr;
    float s = M.flight(data, origin, dir, t, channel, u, rng.next_bits(), tr);
    bool scattered = s < t;
    float3 throughput = hot_throughput(w1);
    if (scattered)
    {
        MediumPoint m = M.flight_point(data, origin + dir * s);
        float density = dot(m.sigma_t * tr, float3(1.0 / 3.0));
        if ((w0.w & HOT_COUNTED) != 0 && density > 0.0 && any(m.emission > 0.0))
        {
            float4 gathered = asfloat(load_coherent(at + 3));
            store_coherent(at + 3, asuint(float4(gathered.xyz + throughput * m.emission * tr / density, gathered.w)));
        }
        throughput *= density > 0.0 ? m.sigma_s * tr / density : float3(0.0);
    }
    else
    {
        float p = dot(tr, float3(1.0 / 3.0));
        throughput *= p > 0.0 ? tr / p : float3(0.0);
        if (words.z != 0)
            origin += dir * t;
    }
    store_coherent(at, uint4(asuint(origin), hot_flags(w0.w, rng.dimension)));
    store_coherent(at + 1, uint4(w1.xy, as_halves(throughput.xy), as_halves(float2(throughput.z, halves(w1.w).y))));
    words = uint4(asuint(s), MEDIUM_LINKED, scattered ? 1 : 0, words.w);
    return scattered;
}

// Adds the light `slot`'s path takes of a cell of the cache, `light`, to `added`. An update path
// that may scatter in a medium leaves it to its raygen, which tells it from what the path met: the
// flag its hot words then hold, 0 elsewhere.
uint take_cell(PathRoot r, uint slot, float3 light, inout float3 added)
{
    if (!may(MAY_SCATTERING) || !from_update(r))
    {
        added += light;
        return 0;
    }
    uint4* record = path_record(r, slot) + UPDATE_VERTEX_AT;
    store_coherent(record + 1, uint4(asuint(light), 0));
    store_coherent(record + 2, uint4(UPDATE_AT_END, 0, 0, 0));
    return HOT_ARRIVED;
}

// The vertex of `slot`'s path in an interior's medium, which its raygen made and weighed the path
// by, what it runs in its payload's second word (`MEDIUM_*`) and whether the path walked in its
// last. At a scatter the first word's distance along its ray, the vertex draws a light weighed by
// the medium's phase function, whose shadow ray the interior's transmittance dims, and its next ray
// from the phase function. A scatter that walks the interior's dense medium leaves the walk in the
// path's cold words (`MEDIUM_WALKS`) for its raygen to run: the walk meets what light the surfaces
// about it send in, but no lamp, so the vertex draws its light among the lamps, which its shadow
// ray reaches where they lie in the interior too. Where a walk stops at its cap (`MEDIUM_CAPPED`)
// it leaves the interior where `capped_exit` says, along a cosine draw, with the share it would yet
// carry out; the path then lies past that surface, and the vertex takes the lights but the
// environment as `InteriorExitScatter` gathers them, which its ray meets for nothing (`PDF_LIT`).
// The walk was the bounce of the vertex where it leaves.
public void path_medium_vertex<M : IMedium>(PathRoot r, uint slot, inout uint4 words)
{
    // The reference's flight through the linked medium runs the vertex where it scatters.
    if (may(MAY_REFERENCE) && may(MAY_MEDIUM) && words.y == MEDIUM_FLIGHT && !linked_flight<M>(r, slot, words))
        return;
    uint word = words.x;
    // A re-run (`MEDIUM_BENT`) weighs the light of the job the vertex left where a manifold walk
    // bent it, from the words the vertex started with.
    uint kind = words.y;
    PathWords at = path_hot(r, slot);
    bool bent = false;
    uint4* walk = nullptr;
    if (may2(MAY2_MANIFOLDS))
    {
        bent = (kind & MEDIUM_BENT) != 0;
        kind &= ~MEDIUM_BENT;
        walk = path_manifold(r, slot);
    }
    // Where no interior scatters, only the linked medium has a vertex.
    if (!may(MAY_SCATTERING))
        kind = MEDIUM_LINKED;
    uint4 w1;
    uint4 w0 = start_words(at, walk, bent, w1);
    uint flags = w0.w;
    flags &= ~(HOT_RAY | HOT_SHADOW | HOT_SHADOW_FAR | HOT_CAMERA | HOT_MEDIUM | HOT_DIFFUSE | HOT_WINDOW | HOT_ANY_SIDE);
    uint2 pixel = slot_pixel(r, slot);
    // Only an interior's dense walk stops at its cap.
    bool capped = kind == MEDIUM_CAPPED;
    float3 dir = oct_decode_snorm16(w1.x);
    float3 point = asfloat(w0.xyz) + (capped ? float3(0.0) : dir * asfloat(word));
    float3 normal = float3(0.0);
    float3 throughput = hot_throughput(w1);
    uint4* cold = path_cold(r, slot);
    Sampler rng = path_sampler(r, pixel);
    rng.dimension = flags >> HOT_DIMENSION_SHIFT;
    ModeCounts mode = mode_counts(r);
    // A re-run ends in no cache and draws no light.
    if (may2(MAY2_MANIFOLDS))
    {
        if (bent)
        {
            mode.cache = false;
            mode.count_nee = false;
        }
    }
    uint scattered = (flags >> HOT_DEPTH_SHIFT) & HOT_DEPTH_MASK;
    if (may(MAY_SCATTERING) && kind == MEDIUM_WALKS_DEEP)
    {
        float3 sigma_s = asfloat(load_coherent(cold + cold_scatter_word()).xyz);
        kind = !bent && interior_deep(r, cold, load_interior(cold).innermost(), point, 1.0 / max_component(sigma_s)) ? MEDIUM_WALKS : MEDIUM_SCATTERS;
        words.y = kind;
    }
    // Past a scatter in a medium or a way out of a walk every light the path finds is its own.
    if (path_caustics(r) && !bent)
        store_chain(path_chain(r, slot), new_chain(), new_chain());
    bool dense = kind == MEDIUM_WALKS;
    bool walked = capped || dense || words.w != 0;
    bool inside = may(MAY_SCATTERING) && (flags & HOT_INTERIOR) != 0;
    float3 sigma = float3(0.0);
    // The interior the vertex's light lies in: past the surface, the one outside the walk's.
    uint beyond = MATERIAL_NONE;
    // The phase function of the medium the vertex scatters in: an interior's, or the linked one's
    // at the point, which lies outside every interior.
    bool linked = may(MAY_REFERENCE) && may(MAY_MEDIUM) && kind == MEDIUM_LINKED;
    float anisotropy = 0.0;
    MediumPoint at_point = MediumPoint();
    if (linked)
        at_point = M.flight_point(r.scene.medium, point);
    else
        anisotropy = asfloat(load_coherent(cold + cold_scatter_word()).w);
    float ior = 1.0;
    if (capped)
    {
        uint medium;
        Walk e = load_walk(cold, r.frame, medium);
        anisotropy = e.volume.anisotropy;
        uint4 entry = load_coherent(cold + cold_entered_word());
        point = asfloat(entry.xyz);
        normal = oct_decode_snorm16(entry.w);
        float2 u_exit = rng.next2();
        // A re-run's light took the share in the run that kept it, whose way out the entry's words
        // hold.
        if (!bent)
        {
            CappedExit out = capped_exit(r, e, asfloat(w0.xyz), dir, point, normal, true, medium, cold, u_exit);
            throughput *= out.share;
            if (out.met)
            {
                point = out.position;
                normal = out.geometric_normal;
                store_entered(cold, point, normal, out.origin, MATERIAL_NONE);
            }
        }
        float3 tangent, bitangent;
        orthonormal_basis(normal, tangent, bitangent);
        dir = normalize(from_local(sample_cosine_hemisphere(rng.next2()), tangent, bitangent, normal));
        // The light lies past the surface, outside the interior the walk went through, which the
        // path leaves, or in the body whose surface it entered it by.
        Interior interior = load_interior(cold);
        ior = e.ior;
        uint other = MATERIAL_NONE;
        if (may3(MAY3_PRIORITIES))
        {
            other = entered_past(cold);
            ior = walk_out_ior(r.scene, medium, other, interior);
        }
        if (other != MATERIAL_NONE)
            interior.cross(r.scene, other, true);
        else
            interior.cross(r.scene, medium, false);
        inside = interior.count > 0;
        if (inside)
            beyond = interior.innermost();
        sigma = outside_medium(r.scene, cold, interior, true).sigma_t;
        flags = inside ? flags | HOT_INTERIOR : flags & ~HOT_INTERIOR;
        // The way out is a refraction, which scales radiance as a BSDF's does.
        throughput *= ior * ior;
        // The vertex counts as the walk's scatter did.
        scattered--;
    }
    else if (inside)
    {
        sigma = interior_sigma(cold);
        beyond = PATH_MEDIUM;
    }
    // A scatter is a bounce; a walk's way out is the bounce its walk took.
    uint opaque = scattered + 1;
    flags = (flags & ~(HOT_DEPTH_MASK << HOT_DEPTH_SHIFT)) | (min(opaque, HOT_DEPTH_MASK) << HOT_DEPTH_SHIFT);
    float2 cone = halves(load_coherent(at + 2).x);
    if (!capped)
        cone.x += cone.y * asfloat(word);
    bool alive = carries(throughput) && opaque <= max_bounces(r) + 1;
    bool update = may(MAY_SCATTERING) && from_update(r) && !bent;
    // As at a surface, an update path ends in a settled cell from its third vertex on, and a view's
    // from its second, past a ray of a few of the cell's edges.
    bool view_ends = may(MAY_SCATTERING) && from_view(r) && inside && !capped && !dense && scattered >= 1 && (w0.w & HOT_COUNTED) != 0;
    bool ended = !alive;
    float3 taken = float3(0.0);
    if ((update && scattered >= 2 || view_ends) && alive && mode.cache)
    {
        CacheCell cell = cache_medium_cell(r.cache, r.scene, point, load_interior(cold).innermost(), rng.next4(), true);
        bool ends = update ? !cache_key_over(cell.key, load_coherent(path_record(r, slot) + UPDATE_CELL_AT).xyz) : cell.size * CACHE_MIN_RAY_CELLS < asfloat(word);
        float3 cached;
        if (ends && cache_read_medium(r.cache, r.scene, cell.key, cell.carry, false, cached))
        {
            taken = throughput * cached;
            ended = true;
        }
    }
    // The last bounce's scatter takes the cache's light where a cell covers it, as a surface does.
    if (!alive && mode.cache && !capped && !dense && (w0.w & HOT_COUNTED) != 0 && carries(throughput))
        taken = throughput * interior_ambient(r, point, linked ? MATERIAL_NONE : load_interior(cold).innermost(), dir, rng);
    if (ended)
    {
        if (any(taken > 0.0))
        {
            float3 added = float3(0.0);
            flags |= take_cell(r, slot, taken, added);
            add_radiance(at, added);
        }
        // No walk starts.
        words.y = MEDIUM_SCATTERS;
        store_coherent(at, uint4(0, 0, 0, hot_flags(flags, rng.dimension)));
        return;
    }
    bool counted = path_counted(r, scattered, walked);
    flags = counted ? flags | HOT_COUNTED : flags & ~HOT_COUNTED;
    InteriorExitScatter way_out = { normal, ior, 1.0 };
    if (capped)
        way_out = interior_exit(normal, ior);
    MediumScatter<M> scatter = { capped, capped && mode.count_bsdf, dense, anisotropy, dir, way_out, linked, r.scene.medium, at_point };
    // The way out takes its lights by its next-event estimation, and its ray the environment.
    bool lit = capped && mode.count_nee && !mode.one_technique;
    bool estimates = mode.count_nee && counted && bounce_candidates(r) > 0 && (!dense || (may(MAY_LOCAL_LIGHTS) && r.set.local_lights > 0));
    bool weight_one = mode.one_technique || capped || dense;
    // The scatter's dimensions come before the light's, but it is drawn after (`path_vertex`).
    Sampler ahead = rng;
    rng.dimension += 2;
    LightPick k = resample_light<false>(r, scatter, point, normal, pixel, bounce_candidates(r), estimates, 1.0, weight_one, false, rng);
    float4 u = ahead.next4();
    float u_roulette = ahead.next();
    float3 wi = capped ? dir : sample_hg(scatter.anisotropy, dir, u.xy);
    if (linked)
    {
        float unused;
        wi = M.sample_phase(r.scene.medium, at_point, dir, u.xyz, unused);
    }
    if (may2(MAY2_MANIFOLDS))
    {
        if (bent)
            wi = bent_direction(walk);
    }
    float3 scatter_f;
    float scatter_pdf;
    float3 scatter_diffuse;
    float3 unused;
    float unused_pdf;
    pick_values(scatter, k, false, float3(1.0), bent || !(capped || dense), wi, scatter_f, scatter_pdf, scatter_diffuse, false, float3(0.0), unused, unused_pdf);
    if (may2(MAY2_MANIFOLDS))
    {
        if (bent)
        {
            bent_add(r, slot, walk, at, scatter_f, float3(0.0), true);
            return;
        }
    }
    if (update)
    {
        uint4* record = path_record(r, slot) + UPDATE_VERTEX_AT;
        store_coherent(record, uint4(asuint(point), load_interior(cold).innermost()));
        store_coherent(record + 1, uint4(asuint(throughput), pack_rgb9e5(float3(1.0))));
        store_coherent(record + 2, uint4(UPDATE_AT_SCATTER, 0, 0, 0));
        flags |= HOT_ARRIVED;
    }
    float3 onward = throughput;
    // The linked medium's draw is not its phase function's, which weighs the next ray.
    if (linked)
        onward *= scatter_pdf > 0.0 ? scatter_f / scatter_pdf : float3(0.0);
    float job_blue = 0.0;
    uint job_light = NO_LIGHT;
    // Surfaces block a lamp outside the interior but where they cast no shadow from it, and what
    // light it sends in through them is the walk's.
    if (dense && k.weight > 0.0 && (k.kind & LIGHT_SAMPLE_UNSHADOWED) != 0 && interior_reach(r, load_interior(cold).innermost(), point, k.dir, k.distance) < k.distance)
        k.weight = 0.0;
    if (k.weight > 0.0)
    {
        float3 origin = capped ? entered_origin(cold, point, normal, k.dir) : point;
        float3 before;
        float3 e = picked_light(r, k, throughput, 1.0, weight_one, before);
        bool walks = !dense && pick_walks(r, k);
        e *= medium_toward<M>(r, origin, k, inside, sigma, walks);
        store_job(at, k, origin, point, e, beyond, flags, job_blue, job_light);
        if (may2(MAY2_MANIFOLDS))
        {
            if (walks && job_walks(r, k, pixel, rng.dimension, point, origin, inside, before, SCATTER_WALKS))
            {
                walk_job(at, k, origin, point, flags);
                job_light = inside ? MANIFOLD_JOB_INSIDE : MANIFOLD_JOB_OUTSIDE;
                keep_ray(r, slot, w0, w1, words, 0.0, BENT_MEDIUM);
                manifold_job(r, slot, walk_source(k, inside ? MANIFOLD_LIST_COLD : MANIFOLD_LIST_NONE), point, float3(0.0), before, 0, false);
            }
        }
    }
    if (dense)
    {
        Interior interior = load_interior(cold);
        uint medium = interior.innermost();
        float walk_ior = interior_ior(r.scene, medium) / interior_ior(r.scene, interior.outside(medium, medium));
        float4 medium_scatter = asfloat(load_coherent(cold + cold_scatter_word()));
        InteriorMedium im = { sigma, medium_scatter.xyz, medium_scatter.w };
        store_walk_words(cold, walk_interior(point, dir, im, walk_ior, rng), medium);
        store_coherent(cold + cold_into_word(), uint4(asuint(dir), 0));
        store_coherent(at, uint4(w0.xyz, hot_flags(flags, rng.dimension)));
        store_coherent(at + 2, uint4(as_halves(cone), asuint(job_blue), 0, job_light));
        return;
    }
    // The phase function draws its own density, so the next ray keeps the throughput; a way out is
    // the direction the cosine draw took.
    bool goes = (capped || scatter_pdf > 0.0) && (capped || roulette_survives(r, opaque, u_roulette, onward)) && carries(onward);
    // A scatter's next ray leaves from the point itself: no offset for the medium to cover. A way
    // out's leaves the interior, and the medium of an outer one covers its offset too.
    float3 origin = capped ? entered_origin(cold, point, normal, wi) : point;
    uint offset = 0;
    if (capped && inside)
    {
        offset = pack_signed9e5(origin - point);
    }
    if (goes)
    {
        cone.y += 1.0;
        flags |= HOT_RAY | (capped ? HOT_DIFFUSE : HOT_MEDIUM);
        // The surface's normal is what the way out's light pick drew by, and the lights its ray
        // meets are weighed with.
        store_coherent(at, uint4(asuint(origin), hot_flags(flags, rng.dimension)));
        store_coherent(at + 1, uint4(oct_encode_snorm16(wi), capped ? oct_encode_snorm16(normal) : 0, as_halves(onward.xy), as_halves(float2(onward.z, mode.count_nee ? 1.0 : 0.0))));
        float4 gathered = asfloat(load_coherent(at + 3));
        store_coherent(at + 3, asuint(float4(gathered.xyz, capped ? (lit ? PDF_LIT : 0.0) : scatter_pdf)));
    }
    else
        store_coherent(at, uint4(0, 0, 0, hot_flags(flags, rng.dimension)));
    store_coherent(at + 2, uint4(as_halves(cone), asuint(job_blue), offset, job_light));
}

// Stores in a path's cold words `cold` the surface at `point` with outward normal `n` that it
// entered an interior through, or leaves it by, how rays leave it (`entered_origin`) and the
// material of the body it left there where the surface is that body's (`entered_past`), else
// MATERIAL_NONE.
void store_entered(uint4* cold, float3 point, float3 n, SurfaceOrigin o, uint past)
{
    store_coherent(cold + cold_entered_word(), uint4(asuint(point), oct_encode_snorm16(n)));
    store_coherent(cold + cold_entered_word() + 1, uint4(asuint(o.error), asuint(o.plane), asuint(o.scale), past));
}

// The material of the body outside the surface that a path with cold words `cold` last entered an
// interior through, where that surface is the body's and not the interior's own, else
// MATERIAL_NONE.
uint entered_past(uint4* cold)
{
    return load_coherent(cold + cold_entered_word() + 1).w;
}

// Where a ray along `dir` leaves the surface at `point` with outward normal `n` that `slot`'s path
// last entered an interior through, as its cold words `cold` keep its origin.
float3 entered_origin(uint4* cold, float3 point, float3 n, float3 dir)
{
    float3 w = asfloat(load_coherent(cold + cold_entered_word() + 1).xyz);
    SurfaceOrigin o = { w.x, w.y, w.z };
    return ray_origin(point, n, dir, o);
}

// Commits the triangles of material `owner` that a ray along `dir` meets from their back.
struct FarSide : IAnyHit
{
    SceneRoot* scene;
    uint owner;
    float3 dir;

    bool accept(Candidate c)
    {
        TracedTriangle t;
        if (c.cluster_id < 0 || !traced_triangle(scene, c.instance_index, uint(c.cluster_id), c.primitive_index, false, t) || t.material != owner)
            return false;
        float3 n;
        traced_area(t, n);
        return dot(n, dir) > 0.0;
    }
}

// How far the interior of material `owner` reaches from `point` in it along unit `dir`, m: to where
// its own surface lies, past what else lies in it, or `range` where it lies past that.
float interior_reach(PathRoot r, uint owner, float3 point, float3 dir, float range)
{
    FarSide side = { r.scene, owner, dir };
    Hit h = trace_closest(scene_traced(r.scene), path_ray(point, dir, range), MASK_DIELECTRIC, RAY_FLAG_FORCE_NON_OPAQUE | RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, side);
    return h.hit ? h.t : range;
}

// Whether the interior of material `owner` is `depth` m deep at `point` in it, along the normal of the
// surface a path entered it by, which its cold words `cold` hold: from that surface's plane to where
// the interior's own surface lies past the point. Never where the path entered by none.
bool interior_deep(PathRoot r, uint4* cold, uint owner, float3 point, float depth)
{
    uint4 entry = load_coherent(cold + cold_entered_word());
    if (entry.x == NO_ENTRY)
        return false;
    float3 down = -oct_decode_snorm16(entry.w);
    float left = depth - max(0.0, dot(point - asfloat(entry.xyz), down));
    return left <= 0.0 || interior_reach(r, owner, point, down, left) >= left;
}

// What a layer's stage hands the callable of the vertex where an interior's real-time walk meets
// its surface (`path_walk_meets`): the parameters its BSDF there is prepared from, its shading
// and geometric normals on the material's front side, the IOR outside it and the payload its hit
// was invoked with, but not its view, which the walk's words hold; and what the callable hands back:
// in `next`, which on the way in is 1 for a re-run that weighs the light of the job a manifold walk
// bent, `PAYLOAD_GOES_ON` where the walk goes on, and in `job_exterior`, which on the way in is the
// surface's coordinate scale (`PathVertex.origin_scale`), the IOR of the medium the vertex's shadow job
// lies in. `met` is what it met: the TLAS instance, the cluster id and the part (`SurfaceHit.part`).
public struct WalkMeetCall
{
    BsdfParams p;
    float3 normal;
    float exterior;
    float3 geometric_normal;
    uint next;
    float job_exterior;
    uint4 input;
    uint3 met;
}

// The box that holds what a walk met as a point sees it: `into` takes a way from the point to the
// box's space, where the point lies at `from` and the box reaches `half` to each side.
struct ExitBox
{
    float3x3 into;
    float3 from;
    float3 half;

    // Whether `way` from the point ends in it.
    bool holds(float3 way)
    {
        return all(abs(from + mul(into, way)) <= half);
    }
}

// A box that holds every way.
ExitBox unbounded_box()
{
    ExitBox b = { float3x3(0.0), float3(0.0), float3(1.0) };
    return b;
}

// The box about what a walk met (`WalkMeetCall.met`) as `point` sees it, every way's where it has no
// bounds. It reaches past the bounds by the rounding of points up to `scale` m, so that light through
// a face on the box counts.
ExitBox exit_box(SceneRoot* s, uint3 met, float3 point, float scale)
{
    ExitBox b = unbounded_box();
    Placement pl;
    float3 lo, hi;
    if (traced_bounds(s, met.x, met.y, met.z, pl, lo, hi))
    {
        b.into = linear_inverse(pl.linear);
        b.from = mul(b.into, point - pl.translation) - 0.5 * (lo + hi);
        b.half = 0.5 * (hi - lo) + mul(abs(b.into), float3(ray_clearance(scale)));
    }
    return b;
}

// Caps what light through a small part of a face weighs. Light is lost where the lobe leaves by
// the part less than about one time in this many.
static const uint BOX_DRAWS = 16;

// One over the chance that the exit lobe `exit`, from a scatter `depth` below the plane of outward
// normal `n`, leaves through the plane's part in `box` for a direction outside the plane, on average:
// the draws it takes, at most `BOX_DRAWS`.
float box_weight(ExitBox box, InteriorExitScatter exit, float3 n, float depth, inout Sampler rng)
{
    float3 t, b;
    orthonormal_basis(exit.n, t, b);
    uint draws = 1;
    for (; draws < BOX_DRAWS; draws++)
    {
        float3 u = rng.next4().xyz;
        // Drawn outside and refracted in.
        float3 o = sample_cosine_hemisphere(u.xy);
        float3 out = from_local(o, t, b, exit.n);
        float3 way = -refract(-out, exit.n, 1.0 / exit.eta);
        float along = dot(way, n);
        if (along > 0.0 && box.holds(way * (depth / along)) && dot(out, n) > 0.0 && u.z < exit.transmission(o.z))
            break;
    }
    // The mean transmission takes out the draws the surface reflected.
    return float(draws) / exit.scale;
}

// What a meeting's draw did, which the interior's words keep for a re-run (`cold_draw_word()`).
static const uint DRAW_LEAVES = 1;
static const uint DRAW_LOST = 2;

// The scatter of the vertex where an interior's real-time walk meets its surface from inside: the
// surface's BSDF `b` seen from the walk's arrival, prepared at its shading normal `normal` from `p`
// with the IOR outside `exterior`. A light pick weighs its candidates by `density` alone; the
// vertex evaluates its winner and its draw through one site (`value`). Light through the surface
// takes the BSDF's value toward it, but where the vertex weighs it by the scatter that the step to
// the surface started at (`conditioned`). That is by what that scatter sends through the surface's
// plane, of outward geometric normal `n`, toward it over what it sent along the step: the scatter
// was reached along `into`, `depth` below the plane, the step reached the surface along `travel`,
// its throughput was divided by the step's chance and multiplied by the least dense channel's
// transmittance over it, exp(-`shift`), and the medium's `extinction` takes the rest. The scatter's
// direction toward the surface is drawn for each light as a way in, in the BSDF's frame with
// numbers `u`, through a rough surface, and is the refraction of the light's direction through a
// smooth one; the BSDF seen back along that direction passes the light in. The smooth surface's
// exit lobe from inside (`exit`) stands for the step's draw, and the surface's chance of letting
// the walk out along the step divides it: `draws` rough draws on average, or the smooth draw's
// `chance`. The lobe lies about the BSDF's normal, not the plane's, so that the two have one
// critical angle: past it no walk leaves, which would lose the lobe's share there. Nor does one leave
// where the plane's outside and the BSDF's part, so light counts only along steps that the smooth
// surface sends outside both. The plane goes on past the body, so it counts only where its way
// crosses the plane in the box about what the walk met (`box`). Both are over the lobe's chance of
// leaving so, one over `boxed` on average.
struct WalkMeetScatter : ILightDensity
{
    Bsdf b;
    BsdfParams p;
    float3 normal;
    float exterior;
    bool conditioned;
    bool skip_environment;
    float3 n;
    float3 travel;
    float3 into;
    float depth;
    float shift;
    float3 extinction;
    float anisotropy;
    InteriorExitScatter exit;
    float draws;
    float chance;
    float3 u;
    ExitBox box;
    float boxed;

    bool specular_only()
    {
        return false;
    }

    override bool no_environment()
    {
        return skip_environment;
    }

    float density(float3 wi)
    {
        return conditioned ? exit.pdf(wi) : b.density(wi);
    }

    // The value toward `wi`, BSDF x cos, of the walk's draw from its arrival, or of a `light`, and
    // the density its pick weighs `wi` by.
    float3 value(float3 wi, bool light, out float pdf)
    {
        pdf = 0.0;
        if (light && !sides_agree(normal, n, wi))
            return float3(0.0);
        Bsdf seen = b;
        float scale = 1.0;
        bool weighed = light && conditioned;
        float3 toward = float3(0.0);
        float along = 0.0;
        float3 out = -b.n;
        if (weighed)
        {
            float own = exit.leaves(travel, n);
            if (!b.mirror)
            {
                // The way in, in a frame of the surface's normal out of the medium.
                float3 across = b.bitangent();
                float3 s = float3(dot(wi, b.t), -dot(wi, across), dot(wi, out));
                if (!(s.z > 0.0))
                    return float3(0.0);
                float drawn;
                float3 r = rough_way_in(b.alpha, 1.0 / b.eta_refraction, s, u, EVEN_WAYS_IN, drawn);
                toward = -(r.x * b.t - r.y * across + r.z * out);
                scale = draws * own / drawn;
            }
            else
            {
                toward = -refract(-wi, out, b.eta_refraction);
                // The refraction's measure inside over outside, without the radiance scale, which
                // the exit lobe's normalization holds already.
                float ct = dot(toward, out);
                if (!(ct > 0.0))
                    return float3(0.0);
                scale = own / chance * dot(wi, out) / ct * b.eta_refraction * b.eta_refraction;
            }
            along = dot(toward, n);
            if (!(along > 0.0) || !box.holds(toward * (depth / along)))
                return float3(0.0);
            scale *= boxed;
            seen = bsdf_prepare(p, normal, normal, -toward, exterior);
        }
        float3 f;
        if (weighed && b.mirror)
        {
            float3 refracted;
            f = seen.refraction(refracted);
        }
        else
        {
            float density;
            f = seen.eval_and_pdf(wi, density);
            if (!weighed)
            {
                pdf = density;
                return f;
            }
        }
        pdf = exit.pdf(wi);
        return f * scale * hg_phase(anisotropy, dot(into, toward)) / hg_phase(anisotropy, dot(into, travel)) * exp(shift - extinction * depth / along);
    }
}

// The vertex where an interior's real-time walk of `slot`'s path meets the interior's own surface
// from inside, which the surface's layer stage resolved into `c`: the hot words hold the walk's
// step there as a ray, its origin and direction, and the walk's throughput where it reached the
// surface, the walk words the walk with its steps, and the interior words the step's length and the
// scatter it started from (`cold_into_word()`, `cold_step_word()`). The surface's BSDF seen along
// the walk's arrival draws what the walk does, as the reference's vertex there draws it: past a
// reflection the walk goes on inside from the surface (`PAYLOAD_GOES_ON`), where the draw is lost
// it ends, and along a transmission it leaves, its way out the path's next ray, past the surface.
// From `INTERIOR_EXACT_ROUGHNESS`, and below it where no scatter started the step there, the vertex
// takes the light through a rough surface wherever the walk meets it, as the reference does,
// weighed against the way out's ray: through a narrow lobe that ray finds a wide light far more
// often. Else a way out from a scatter takes the lights but the environment, weighed by that
// scatter (`WalkMeetScatter`), and its ray takes the environment and meets the others for nothing
// (`PDF_LIT`). One from none through a smooth surface takes none, as a mirror's ray takes all its
// light. The walk was the bounce of each meeting.
public void path_walk_meets<M : IMedium>(PathRoot r, uint slot, inout WalkMeetCall c)
{
    PathWords at = path_hot(r, slot);
    uint4* cold = path_cold(r, slot);
    // A re-run weighs the light of the job the vertex left where a manifold walk bent it, from the
    // words the vertex started with, whose ray reached the surface, and the draw it kept.
    bool bent = false;
    uint4* walk = nullptr;
    if (may2(MAY2_MANIFOLDS))
    {
        bent = c.next != 0;
        walk = path_manifold(r, slot);
    }
    float scale = c.job_exterior;
    c.next = 0;
    c.job_exterior = 0.0;
    uint4 w1;
    uint4 w0 = start_words(at, walk, bent, w1);
    float4 step = asfloat(load_coherent(cold + cold_step_word()));
    uint flags = w0.w & ~(HOT_RAY | HOT_SHADOW | HOT_SHADOW_FAR | HOT_CAMERA | HOT_MEDIUM | HOT_DIFFUSE | HOT_WINDOW | HOT_ANY_SIDE);
    uint2 pixel = slot_pixel(r, slot);
    float3 travel = oct_decode_snorm16(w1.x);
    // The hot words hold the walk's step as the ray that reached the surface.
    float3 point = asfloat(w0.xyz) + travel * step.w;
    float3 reached = hot_throughput(w1);
    float3 n = c.geometric_normal;
    // The walk's ray met the traced triangle at the point, so its rays leave past rounding alone:
    // at the surface's coordinates and at the step's length.
    SurfaceOrigin o = { 0.0, 0.0, max(scale, step.w) };
    uint medium;
    Walk e = load_walk(cold, r.frame, medium);
    uint4 last = load_coherent(cold + cold_into_word());
    float length = asfloat(last.w);
    bool scattered = length >= 0.0;
    Sampler rng = path_sampler(r, pixel);
    rng.dimension = flags >> HOT_DIMENSION_SHIFT;
    ModeCounts mode = mode_counts(r);
    // A re-run draws no light.
    if (may2(MAY2_MANIFOLDS))
    {
        if (bent)
            mode.count_nee = false;
    }
    Bsdf b = bsdf_prepare(c.p, c.normal, n, -travel, c.exterior);
    bool exact = !b.mirror && (!scattered || b.alpha_iso >= INTERIOR_EXACT_ROUGHNESS * INTERIOR_EXACT_ROUGHNESS);
    InteriorExitScatter way_out = interior_exit(-b.n, 1.0 / b.eta_refraction);
    // The draw, from the walk's own numbers. A rough way out weighed by its scatter follows it with
    // fresh draws from the same arrival until one leaves, as many as one over the chance that a draw
    // leaves on average; a step that the smooth exit lobe sends out by none takes no light through
    // the plane, and needs no count.
    BsdfDraw first = BsdfDraw();
    uint drew = 0;
    float draws = 1.0;
    float chance = 0.0;
    float boxed = 1.0;
    if (!bent)
    {
        bool counts = !b.mirror && !exact && way_out.leaves(travel, n) > 0.0;
        for (uint i = 0;; i++)
        {
            BsdfDraw d = b.draw(e.rng.next4().xyz);
            bool out = d.drawn && (d.lobe & LOBE_TRANSMISSION) != 0 && sides_agree(c.normal, n, d.wi);
            if (i == 0)
            {
                first = d;
                drew = !d.drawn || !sides_agree(c.normal, n, d.wi) ? DRAW_LOST : out ? DRAW_LEAVES : 0;
                if (!(out && counts))
                    break;
                draws = 0.0;
            }
            else
            {
                draws += 1.0;
                if (out)
                    break;
            }
        }
        if (first.delta)
            chance = b.drawn_sample(first, float3(0.0), 0.0, float3(0.0)).pdf;
    }
    else
    {
        uint4 kept = load_coherent(cold + cold_draw_word());
        drew = kept.x;
        draws = asfloat(kept.y);
        chance = asfloat(kept.z);
        boxed = asfloat(kept.w);
    }
    bool leaves = drew == DRAW_LEAVES;
    // A way out no scatter started through a smooth surface is a mirror's.
    bool mirror = leaves && b.mirror && !scattered;
    // The ways out weighed by their scatter, whose vertex takes the lights for their rays, which meet
    // them for nothing; their next-event estimation leaves the environment to the rays where they
    // count.
    bool conditioned = leaves && !exact && !mirror;
    // Past a way out every light the path finds is its own.
    if (path_caustics(r) && !bent && leaves)
        store_chain(path_chain(r, slot), new_chain(), new_chain());
    // The vertex counts as the walk's scatter did: the walk was its bounce.
    uint depth = (flags >> HOT_DEPTH_SHIFT) & HOT_DEPTH_MASK;
    bool counted = path_counted(r, depth - 1, true);
    flags = counted ? flags | HOT_COUNTED : flags & ~HOT_COUNTED;
    // Weighed by the scatter its step started from, a way out's light takes the walk's throughput
    // over the chance of that step.
    float3 throughput = conditioned ? step.xyz : reached;
    bool alive = carries(throughput) && depth <= max_bounces(r) + 1;
    float3 extinction = e.volume.extinction;
    float shift = min(extinction.x, min(extinction.y, extinction.z)) * length;
    WalkMeetScatter scatter = { b, c.p, c.normal, c.exterior, conditioned, conditioned && mode.count_bsdf, n, travel, asfloat(last.xyz), length * dot(travel, n), shift, extinction, e.volume.anisotropy, way_out, draws, chance, float3(0.0), unbounded_box(), boxed };
    float4 u = rng.next4();
    scatter.u = u.xyz;
    bool lit = conditioned && mode.count_nee && !mode.one_technique;
    bool estimates = alive && mode.count_nee && counted && bounce_candidates(r) > 0 && (exact || conditioned);
    // A way out leaves the interior the walk went through; the light of a meeting lies outside it.
    bool inside = false;
    uint beyond = MATERIAL_NONE;
    float3 sigma = float3(0.0);
    if (leaves || estimates)
    {
        Interior interior = load_interior(cold);
        interior.cross(r.scene, medium, false);
        inside = interior.count > 0;
        beyond = inside ? interior.innermost() : MATERIAL_NONE;
        sigma = outside_medium(r.scene, cold, interior, leaves && !bent).sigma_t;
    }
    if (leaves)
        flags = inside ? flags | HOT_INTERIOR : flags & ~HOT_INTERIOR;
    bool weight_one = mode.one_technique || conditioned;
    LightPick k = resample_light<false>(r, scatter, point, n, pixel, bounce_candidates(r), estimates, 1.0, weight_one, false, rng);
    if (conditioned && (bent || k.weight > 0.0))
    {
        scatter.box = exit_box(r.scene, c.met, point - travel * length, max(max_component(abs(point)), o.scale));
        if (!bent)
            scatter.boxed = box_weight(scatter.box, way_out, n, scatter.depth, e.rng);
    }
    if (may2(MAY2_MANIFOLDS) && !bent)
        store_coherent(cold + cold_draw_word(), uint4(drew, asuint(draws), asuint(chance), asuint(scatter.boxed)));
    // The draw's value and the winner's, or a re-run's toward the bent direction, through one
    // evaluation of the surface.
    float3 drawn_f = float3(0.0);
    float drawn_pdf = 0.0;
    for (uint i = 0; i < 2; i++)
    {
        bool light = i == 1;
        if (light ? !(bent || k.weight > 0.0) : bent || !first.drawn || first.delta)
            continue;
        float3 dir = first.wi;
        if (light)
            dir = k.dir;
        if (may2(MAY2_MANIFOLDS))
        {
            if (light && bent)
                dir = bent_direction(walk);
        }
        float density;
        float3 f = scatter.value(dir, light, density);
        if (light)
        {
            k.f = f;
            k.scatter_pdf = density;
        }
        else
        {
            drawn_f = f;
            drawn_pdf = density;
        }
    }
    if (may2(MAY2_MANIFOLDS))
    {
        if (bent)
        {
            bent_add(r, slot, walk, at, k.f, float3(0.0), true);
            return;
        }
    }
    BsdfSample s = b.drawn_sample(first, drawn_f, drawn_pdf, float3(0.0));
    float job_blue = 0.0;
    uint job_light = NO_LIGHT;
    if (k.weight > 0.0)
    {
        float3 origin = ray_origin(point, n, k.dir, o);
        float3 before;
        float3 light = picked_light(r, k, throughput, 1.0, weight_one, before);
        // The medium toward the light is what lies past the surface.
        bool walks = pick_walks(r, k);
        light *= medium_toward<M>(r, origin, k, inside, sigma, walks);
        store_job(at, k, origin, point, light, beyond, flags, job_blue, job_light);
        // The job's ray lies outside the walk's interior, whose walls take that medium's IOR.
        if (may(MAY_INTERIORS) && may2(MAY2_THIN_DIELECTRICS))
            c.job_exterior = interior_ior(r.scene, beyond);
        if (may2(MAY2_MANIFOLDS))
        {
            if (walks && job_walks(r, k, pixel, rng.dimension, point, origin, inside, before))
            {
                walk_job(at, k, origin, point, flags);
                job_light = inside ? MANIFOLD_JOB_INSIDE : MANIFOLD_JOB_OUTSIDE;
                keep_ray(r, slot, w0, w1, c.input, step.w, BENT_HIT);
                manifold_job(r, slot, walk_source(k, !inside ? MANIFOLD_LIST_NONE : leaves ? MANIFOLD_LIST_COLD : MANIFOLD_LIST_COLD_OUT), point, n, before, 0, false);
            }
        }
    }
    float3 onward = reached * s.weight;
    uint4 w2 = load_coherent(at + 2);
    // The cone takes the width the surface's hit read its textures with, which the walk's next
    // meeting goes on from as the reference's next vertex does.
    float2 cone = halves(w2.x);
    RayCone hit = { cone.x, cone.y };
    cone.x = cone_width(hit, step.w);
    if (!leaves)
    {
        // The walk goes on inside past a reflection, from off the surface, with the numbers its
        // draws left, and its cone spreads as the reflection's lobe does; where the draw was lost
        // the path ends past the meeting's job.
        if (drew == 0 && s.pdf > 0.0)
        {
            store_coherent(cold + cold_walk_word(), uint4(asuint(walk_reflected_origin(point, n, o)), medium));
            store_coherent(cold + cold_walk_word() + 3, uint4(e.rng.seed, oct_encode_snorm16(s.wi), e.rng.dimension, e.step));
            store_coherent(at + 1, uint4(w1.xy, as_halves(onward.xy), as_halves(float2(onward.z, halves(w1.w).y))));
            cone.y += s.spread;
            c.next = PAYLOAD_GOES_ON;
        }
        store_coherent(at, uint4(asuint(point), hot_flags(flags, rng.dimension)));
        store_coherent(at + 2, uint4(as_halves(cone), asuint(job_blue), w2.z, job_light));
        return;
    }
    bool goes = alive && carries(onward);
    float3 origin = ray_origin(point, n, s.wi, o);
    // A way out's ray leaves the interior, and the medium of an outer one covers its offset too.
    uint offset = 0;
    if (inside)
    {
        offset = pack_signed9e5(origin - point);
    }
    if (goes)
    {
        cone.y += b.mirror ? 1.0 : 2.0 * b.alpha_iso;
        flags |= HOT_RAY | (b.mirror ? HOT_DIFFUSE : 0);
        // The surface's normal is what the way out's light pick drew by, and the lights its ray
        // meets are weighed with.
        store_coherent(at, uint4(asuint(origin), hot_flags(flags, rng.dimension)));
        store_coherent(at + 1, uint4(oct_encode_snorm16(s.wi), oct_encode_snorm16(n), as_halves(onward.xy), as_halves(float2(onward.z, mode.count_nee ? 1.0 : 0.0))));
        float4 gathered = asfloat(load_coherent(at + 3));
        store_coherent(at + 3, asuint(float4(gathered.xyz, conditioned || mirror ? (lit ? PDF_LIT : 0.0) : s.pdf)));
    }
    else
        store_coherent(at, uint4(0, 0, 0, hot_flags(flags, rng.dimension)));
    store_coherent(at + 2, uint4(as_halves(cone), asuint(job_blue), offset, job_light));
}

// Where a walk stopped at its cap leaves: `capped_exit`.
struct CappedExit
{
    float3 share;            // what the walk would yet carry out of its throughput
    bool met;                // a query met the walk's surface; where none did, the rest is unset
    float3 position;
    float3 normal;           // outward, interpolated from the vertices
    float3 geometric_normal; // outward
    SurfaceOrigin origin;    // its error none unless the surface is ORIGIN_DEFAULT
}

// The IOR of interior `medium`, which a walk leaves, over that of what lies outside it there: of
// `past`, the body it entered out of where it leaves by its entry (`entered_past`), else of what
// `list` holds around `medium`.
float walk_out_ior(SceneRoot* s, uint medium, uint past, Interior list)
{
    return interior_ior(s, medium) / interior_ior(s, past != MATERIAL_NONE ? past : list.outside(medium, medium));
}

// Where real-time walk `e`, stopped at its cap at `origin` having reached the scatter there along
// `arrival`, leaves its own surface (in interior `owner` where `interior`, else on copy `owner`),
// and its `capped_walk_share` there. A query from `origin` along `normal`, which it entered by,
// finds the surface near it, whose vertex normals' curvature gives the sphere the walk lies in.
// Diffusion carries light from a point under a plane out over it as rays drawn uniformly over the
// directions toward it do, so the walk leaves where a second query, drawn so about the sphere's
// normal nearest `origin`, meets the surface; where it meets another, at the first. Where the
// first doesn't meet it the walk leaves where it entered, through the plane at `surface`. A
// subsurface walk leaves by no surface without a subsurface lobe, as one that steps to such a
// surface ends there. The queries take every surface as opaque, as the walk takes its own, but go
// on past those that the interiors around it hide, whose list the path's cold words `cold` hold:
// the one at `origin`, and then the one at the surface the walk leaves by.
CappedExit capped_exit(PathRoot r, Walk e, float3 origin, float3 arrival, float3 surface, float3 normal, bool interior, uint owner, uint4* cold, float2 u)
{
    CappedExit x = CappedExit();
    float curvature = 0.0;
    uint mask = interior ? MASK_OPAQUE | MASK_DIELECTRIC : MASK_OPAQUE;
    float3 dir = normal;
    bool hides = may3(MAY3_PRIORITIES) && interior;
    Interior start = Interior();
    if (hides)
        start = load_interior(cold);
    for (uint i = 0; i < 2; i++)
    {
        Hit h;
        TracedTriangle tri = TracedTriangle();
        float3 ng = float3(0.0);
        bool found;
        float3 from = origin;
        Interior along = start;
        for (uint hidden = 0;; hidden++)
        {
            h = trace_closest(scene_traced(r.scene), path_ray(from, dir, positive_infinity()), mask, RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, AcceptAll());
            found = h.hit && (interior || on_instance(r.scene, h.instance_index, owner))
                && traced_triangle(r.scene, h.instance_index, uint(h.cluster_id), h.primitive_index, false, tri);
            if (found)
                traced_area(tri, ng);
            if (!hides || !found || hidden == SURFACE_CROSSINGS || !along.hides(r.scene, tri.material))
                break;
            along.cross(r.scene, tri.material, dot(ng, dir) < 0.0);
            SurfaceOrigin o = { 0.0, 0.0, traced_scale(tri) };
            from = ray_origin(traced_point(tri, h.barycentrics), ng, dir, o);
        }
        if (!found || (interior && tri.material != owner))
            break;
        // The query leaves from inside, so the surface's outward side is the query's.
        ng = dot(ng, dir) < 0.0 ? -ng : ng;
        float3 n[3] = corner_normals(tri, ng);
        float2 bary = h.barycentrics;
        float3 at = unit_direction((1.0 - bary.x - bary.y) * n[0] + bary.x * n[1] + bary.y * n[2], ng);
        float side = dot(at, ng) >= 0.0 ? 1.0 : -1.0;
        float3 outward = side * at;
        float3 point = traced_point(tri, bary);
        MaterialGpu* m = r.scene.materials + tri.material;
        uint lobes = m.lobes | ((m.flags & MATERIAL_HAS_BACK) != 0 ? r.scene.materials[m.back].lobes : 0);
        if (interior || (lobes & MATERIAL_LOBE_SUBSURFACE) != 0)
        {
            x.met = true;
            if (hides)
                store_list(cold, along);
            x.position = point;
            x.normal = outward;
            x.geometric_normal = ng;
            x.origin = surface_origin(point, point, ng, hit_origin(m, tri.origin), tri.error * tri.placement.scale, traced_scale(tri));
        }
        if (i == 0)
        {
            surface = point;
            normal = outward;
            curvature = side * mean_curvature(tri, n);
            float3 nearest = unit_direction(normal + curvature * (origin - surface), normal);
            dir = direction_about(nearest, u.x, TWO_PI * u.y);
        }
    }
    if (hides)
        e.ior = walk_out_ior(r.scene, owner, x.met ? MATERIAL_NONE : entered_past(cold), load_interior(cold));
    x.share = capped_walk_share(r.subsurface_table, e, origin, arrival, surface, normal, curvature);
    return x;
}

// The vertex of `slot`'s path where a subsurface walk leaves through surface `x`, in hot words
// `at` whose throughput holds the walk's, its ray's cone `cone` there: it scatters by the walk's
// exit (`WalkExitScatter`) with the surface's parameters, takes light only along a way its normals
// agree on, by next-event estimation every time, and draws its next ray by the exit's cosine lobe.
// The exit is the walk's bounce, which its entry counted. A walk `capped` at its cap comes with `x`
// where it entered, and leaves by `capped_exit`.
uint path_exit_vertex<M : IMedium>(PathRoot r, uint slot, PathWords at, PathVertex x, float2 cone, uint4 input)
{
    bool capped = input.x != 0;
    // A re-run weighs the light of the job the vertex left where a manifold walk bent it, from the
    // words the vertex started with.
    bool bent = false;
    uint4* walk = nullptr;
    if (may2(MAY2_MANIFOLDS))
    {
        bent = input.y == PAYLOAD_BENT;
        walk = path_manifold(r, slot);
    }
    uint4 w1;
    uint4 w0 = start_words(at, walk, bent, w1);
    uint flags = w0.w & ~(HOT_RAY | HOT_SHADOW | HOT_SHADOW_FAR | HOT_CAMERA | HOT_MEDIUM | HOT_DIFFUSE | HOT_WINDOW | HOT_ANY_SIDE);
    uint2 pixel = slot_pixel(r, slot);
    float3 throughput = hot_throughput(w1);
    Sampler rng = path_sampler(r, pixel);
    rng.dimension = flags >> HOT_DIMENSION_SHIFT;
    float2 u_exit = capped ? rng.next2() : float2(0.0);
    // A re-run's light took the share in the run that kept it, whose way out the exit words hold.
    if (capped && !bent)
    {
        uint owner;
        uint4* cold = path_cold(r, slot);
        Walk e = load_walk(cold, r.frame, owner);
        CappedExit out = capped_exit(r, e, asfloat(w0.xyz), oct_decode_snorm16(w1.x), x.surface.position, x.surface.geometric_normal, false, owner, cold, u_exit);
        throughput *= out.share;
        // The material stays the one the walk entered through, but for its origin policy, as
        // `origin` holds what the way out's own keeps, and its coat's frame, which lies where it
        // entered.
        if (out.met)
        {
            x.surface.bsdf.flags &= ~BSDF_COAT_FRAME;
            x.surface.flags = (x.surface.flags & ~GBUFFER_ORIGIN_MASK) | (ORIGIN_DEFAULT << GBUFFER_ORIGIN_SHIFT);
            x.surface.position = out.position;
            x.surface.normal = out.normal;
            x.surface.geometric_normal = out.geometric_normal;
            x.view = out.normal;
            set_vertex_origin(x, out.origin);
            if (may2(MAY2_MANIFOLDS))
                store_exit(cold, x);
        }
    }
    GSurface g = x.surface;
    ModeCounts mode = mode_counts(r);
    // A re-run draws no light.
    if (may2(MAY2_MANIFOLDS))
    {
        if (bent)
            mode.count_nee = false;
    }
    uint opaque = (flags >> HOT_DEPTH_SHIFT) & HOT_DEPTH_MASK;
    bool counted = path_counted(r, opaque - 1, true);
    flags = counted ? flags | HOT_COUNTED : flags & ~HOT_COUNTED;
    WalkExitScatter f = walk_exit(x, g.bsdf);
    // What the exit hands the gather of the caustic photons' grid: its own lobe, which
    // `pick_values` evaluates toward its normal.
    GatherCall gather = {};
    bool gathers = path_caustics(r) && !bent && caustics_hold_light(r.caustics) && path_gathered(r, counted);
    if (gathers)
        gather = gather_call(x, float3(0.0), float3(0.0), throughput, cone.x, rng);
    bool estimates = mode.count_nee && counted && bounce_candidates(r) > 0;
    // The scatter's dimensions come before the light's, but it is drawn after (`path_vertex`).
    Sampler ahead = rng;
    rng.dimension += 2;
    LightPick k = resample_light<false>(r, f, g.position, g.normal, pixel, bounce_candidates(r), estimates, 1.0, mode.one_technique, false, rng);
    float4 u = ahead.next4();
    float u_roulette = ahead.next();
    float3 tangent, bitangent;
    orthonormal_basis(f.n, tangent, bitangent);
    float3 wi = normalize(from_local(sample_cosine_hemisphere(u.xy), tangent, bitangent, f.n));
    if (may2(MAY2_MANIFOLDS))
    {
        if (bent)
            wi = bent_direction(walk);
    }
    float3 scatter_f;
    float scatter_pdf;
    float3 scatter_diffuse;
    float3 toward_normal;
    float unused;
    pick_values(f, k, false, float3(1.0), true, wi, scatter_f, scatter_pdf, scatter_diffuse, gathers, f.n, toward_normal, unused);
    if (gathers)
    {
        gather.front.xyz = asuint(throughput * toward_normal * PI);
        // The reference's map evaluates the exit's lobe per photon, in a callable of its own.
        if (maps_photons(r.caustics))
        {
            gathers = false;
            call_map_gather(map_gather_call(gather, g.bsdf, x, 1.0, true, false, throughput));
        }
        else
            store_gather(r, slot, gather);
    }
    if (may2(MAY2_MANIFOLDS))
    {
        if (bent)
        {
            bent_add(r, slot, walk, at, scatter_f, float3(0.0), sides_agree(g.normal, g.geometric_normal, wi));
            return 0;
        }
    }
    float job_blue = 0.0;
    uint job_light = NO_LIGHT;
    if (k.weight > 0.0 && sides_agree(g.normal, g.geometric_normal, k.dir))
    {
        float3 origin = vertex_origin(x, k.dir);
        float3 before;
        float3 e = picked_light(r, k, throughput, 1.0, mode.one_technique, before);
        bool inside = may(MAY_INTERIORS) && (flags & HOT_INTERIOR) != 0;
        bool walks = pick_walks(r, k);
        e *= medium_toward<M>(r, origin, k, inside, inside ? interior_sigma(path_cold(r, slot)) : float3(0.0), walks);
        store_job(at, k, origin, g.position, e, inside ? PATH_MEDIUM : MATERIAL_NONE, flags, job_blue, job_light);
        if (may2(MAY2_MANIFOLDS))
        {
            if (walks && job_walks(r, k, pixel, rng.dimension, g.position, origin, inside, before))
            {
                walk_job(at, k, origin, g.position, flags);
                job_light = inside ? MANIFOLD_JOB_INSIDE : MANIFOLD_JOB_OUTSIDE;
                keep_ray(r, slot, w0, w1, input, 0.0, BENT_EXIT);
                manifold_job(r, slot, walk_source(k, inside ? MANIFOLD_LIST_COLD : MANIFOLD_LIST_NONE), g.position, g.normal, before, 0, false);
            }
        }
    }
    bool goes = scatter_pdf > 0.0 && sides_agree(g.normal, g.geometric_normal, wi);
    if (goes)
    {
        throughput *= scatter_f / scatter_pdf;
        goes = roulette_survives(r, opaque, u_roulette, throughput) && carries(throughput);
    }
    if (goes)
    {
        cone.y += 1.0;
        flags |= HOT_RAY | HOT_DIFFUSE;
        store_coherent(at, uint4(asuint(vertex_origin(x, wi)), hot_flags(flags, rng.dimension)));
        store_coherent(at + 1, uint4(oct_encode_snorm16(wi), oct_encode_snorm16(g.normal), as_halves(throughput.xy), as_halves(float2(throughput.z, mode.count_nee ? 1.0 : 0.0))));
        float4 gathered = asfloat(load_coherent(at + 3));
        store_coherent(at + 3, asuint(float4(gathered.xyz, scatter_pdf)));
    }
    else
        store_coherent(at, uint4(0, 0, 0, hot_flags(flags, rng.dimension)));
    store_coherent(at + 2, uint4(as_halves(cone), asuint(job_blue), 0, job_light));
    // The exit's lobe is diffuse: past it the light of a chain is the photons'.
    if (path_caustics(r))
    {
        PathChain past = { float3(0.0), false };
        store_chain(path_chain(r, slot), past, new_chain());
    }
    return gathers ? PAYLOAD_GATHERS : 0;
}

// `path_vertex` for a surface that is no layer: a strand of hair in a stage of that class, else an
// opaque surface.
uint surface_vertex<M : IMedium, let FIRST : uint, L : IVertexLight>(PathRoot r, uint slot, PathWords at, PathVertex x, float3 dir, float t, float2 cone, L emits, uint4 input, out float exterior)
{
    if (BSDF_CLASS == CLASS_HAIR)
        return path_vertex<M, FIRST, L, OnHair, false>(r, slot, at, x, dir, t, cone, emits, OnHair(), input, exterior);
    return path_vertex<M, FIRST, L, OnOpaque, false>(r, slot, at, x, dir, t, cone, emits, OnOpaque(), input, exterior);
}

// The whole vertex of a plain opaque hit `h` of `slot`'s ray, invoked with the ray's cover
// `payload`, through surface `S` with its section material from `material`, in a medium `M`:
// what the hit shader of such a surface runs. A stage made for emitters holds what their light
// is weighed by, and every other none of it.
public void path_hit<S : ISurfaces, M : IMedium, H : IHit, T : ISectionMaterial>(PathRoot r, uint slot, inout uint4 payload, T material, H h)
{
    if (may(MAY_EMITTER))
        path_hit_as<S, M, H, T, true, false>(r, slot, payload, material, h);
    else
        path_hit_as<S, M, H, T, false, false>(r, slot, payload, material, h);
}

// The face step of `slot`'s manifold walk at hit `h` of its face ray on solid glass, which a face
// ray's hit object runs in place of its path record's shader (`face_ray`), so no stage that runs a
// vertex holds any of it: the surface resolved with how it changes about the hit
// (`SurfaceChange`), which on a surface of CHANGE_RESOLVED takes two more resolves at shifts of
// the hit, then the hit's once more last, so nothing of its first resolve is kept across the
// others; and the manifold callable's step there. The payload holds the face ray's path depth in
// its second word, and takes the step's answer.
public void path_face_hit<S : ISurfaces, H : IHit, T : ISectionMaterial>(PathRoot r, uint slot, inout uint4 payload, T material, H h)
{
    uint depth = payload.y;
    payload = uint4(STEP_DARK, 0, 0, 0);
    uint2 pixel = slot_pixel(r, slot);
    float3 dir = h.world_direction();
    RayCone cone = { 0.0, 0.0 };
    HitContext context = hit_context(HIT_SECONDARY, depth, cone, h.t(), texture_tap(r.view, pixel, r.frame, r.seed, depth), false);
    context.chance = pick_chance(pixel, r.frame, r.seed, depth);
    float3 positions[3] = h.corners();
    float2 bary = h.barycentrics();
    float2 shift = float2(0.0);
    TracedTriangle tri;
    HitTriangle traced;
    SurfaceHit sh;
    uint kind = CHANGE_PLAIN;
    uint passes = 1;
    float3 moved_t = float3(0.0);
    float3 moved_b = float3(0.0);
    float4 shifted_t = float4(0.0);
    float4 shifted_b = float4(0.0);
    uint k = 0;
    do
    {
        sh = resolve_hit_input<S, T, false>(r.scene, r.view, dir, h.instance_index(), uint(h.cluster_id()), h.primitive_index(), k == 1 ? bary + float2(shift.x, 0.0) : k == 2 ? bary + float2(0.0, shift.y) : bary, positions, false, context, material, traced, tri);
        if (k == 0 && sh.valid)
        {
            kind = change_kind(r.scene, tri.material);
            if (kind == CHANGE_RESOLVED && walk_crosses(r, sh))
            {
                passes = 4;
                shift = resolve_shifts(r.scene, tri, bary);
            }
        }
        float4 resolved = float4(sh.surface.normal, sh.surface.bsdf.specular_roughness * sh.surface.bsdf.specular_roughness);
        if (k == 1)
        {
            moved_t = sh.surface.position;
            shifted_t = resolved;
        }
        if (k == 2)
        {
            moved_b = sh.surface.position;
            shifted_b = resolved;
        }
        k++;
    } while (k < passes);
    if (!(sh.valid && walk_crosses(r, sh)))
        return;
    GSurface g = sh.surface;
    float4 at = float4(g.normal, g.bsdf.specular_roughness * g.bsdf.specular_roughness);
    float3 moved[2] = { moved_t - g.position, moved_b - g.position };
    float4 shifted[2] = { shifted_t - at, shifted_b - at };
    payload = face_step(r, slot, sh, dir, surface_change(r.scene, tri, kind, bary, positions, false, g, moved, shifted));
}

// `path_hit` of a hit `h` on a layer of the dielectric class: what the hit shader of such a
// surface runs, its vertex crossing into or out of the interior its material bounds.
// A thin wall's hit invoked with a window payload (`window_payload`) runs no vertex: it hands back
// what the wall lets straight through in the payload's first three words.
public void path_layer_hit<S : ISurfaces, M : IMedium, H : IHit, T : ISectionMaterial>(PathRoot r, uint slot, inout uint4 payload, T material, H h)
{
    if (may(MAY_EMITTER))
        path_hit_as<S, M, H, T, true, true>(r, slot, payload, material, h);
    else
        path_hit_as<S, M, H, T, false, true>(r, slot, payload, material, h);
}

// Whether the interiors `slot`'s path in hot words `at` lies in hide the surface of layer `on`
// (`Interior.hides`), which its ray along `dir` met after `t` m with footprint `cone`, the hit's
// first payload word `bits`. The ray then goes straight on, into or out of the interior that the
// surface bounds, and the medium around it stays what it was. Shadow rays end there as at all solid
// glass and a manifold walk crosses it as a face that bends nothing, so past it the ray's light
// counts as past an ideal refraction. A photon may start there, from a light inside the body that
// hides it.
bool passes_hidden(PathRoot r, uint slot, PathWords at, OnLayer on, float3 dir, float t, float2 cone, uint bits)
{
    LayerVertex l = on.l;
    uint4* cold = path_cold(r, slot);
    uint4 w0 = load_coherent(at);
    if ((w0.w & (HOT_INTERIOR | HOT_INTERIOR_HELD)) == 0)
        return false;
    Interior list = load_interior(cold);
    if (!list.hides(r.scene, l.section))
        return false;
    bool photon = from_photon(r);
    bool first = (w0.w & HOT_CAMERA) != 0;
    uint4 w1 = load_coherent(at + 1);
    float3 throughput = hot_throughput(w1);
    // A photon's start weighed the way from its light.
    if ((w0.w & HOT_INTERIOR) != 0 && !(photon && first) && (bits & PAYLOAD_WEIGHED) == 0)
        throughput *= beer(interior_sigma(cold), inside_length(at, dir, t));
    GSurface g = l.x.surface;
    float4 gathered = asfloat(load_coherent(at + 3));
    bool crosses = false;
    float pdf = 0.0;
    if (tracks_may())
    {
        if (may2(MAY2_MANIFOLDS) && photon)
            crosses = photon_track(r, slot, on.face, float2(0.0), g.position);
        else if (on.face)
            crosses = manifold_track(r, slot, at, w0, float2(0.0), l.section, dot(g.geometric_normal, dir) < 0.0);
        if (crosses && !photon)
            pdf = PDF_TRACKED;
        if (!first && !photon && path_tracks(r))
            pdf = ideal_pdf(r, slot, at, gathered.w, pdf, on.face, false);
    }
    list.cross(r.scene, l.section, l.front, g.medium_point);
    store_list(cold, list);
    float3 origin = vertex_origin(l.x, dir);
    if (crosses)
        origin = own_line_origin(g.position, g.geometric_normal, origin, dir);
    uint flags = (w0.w & ~(HOT_SHADOW | HOT_SHADOW_FAR | HOT_CAMERA | HOT_MEDIUM | HOT_WINDOW | HOT_ANY_SIDE | HOT_INTERIOR_HELD)) | HOT_INTERIOR;
    store_coherent(at, uint4(asuint(origin), flags));
    store_coherent(at + 1, uint4(w1.xy, as_halves(throughput.xy), as_halves(float2(throughput.z, ray_run_word(0.0, false)))));
    store_coherent(at + 2, uint4(as_halves(cone), 0, pack_signed9e5(origin - g.position), photon ? load_coherent(at + 2).w : NO_LIGHT));
    store_coherent(at + 3, asuint(float4(gathered.xyz, pdf)));
    return true;
}

// `path_hit` of a stage made for emitters, or not, on a layer or an opaque surface.
void path_hit_as<S : ISurfaces, M : IMedium, H : IHit, T : ISectionMaterial, let EMITTER : bool, let LAYER : bool>(PathRoot r, uint slot, inout uint4 payload, T material, H h)
{
    PathWords at = path_hot(r, slot);
    uint2 pixel = slot_pixel(r, slot);
    bool bent = false;
    if (may2(MAY2_MANIFOLDS))
        bent = payload.y == PAYLOAD_BENT;
    // The ray's cone rides in its cover, so the surface resolves before the path's state loads.
    PathCover c = path_cover(payload);
    float t = h.t();
    float3 dir = h.world_direction();
    RayCone cone = { c.context.cone_width, c.context.cone_spread };
    // Frames average the textures past what the camera sees: a normal map filtered over a bounce's
    // wide cone is flat, and reflects light elsewhere. In real time such hits ask texture streaming
    // only for their cone's mips. A manifold walk's face rays read a layer's finest (`path_face_hit`),
    // and the two have to bend light about one normal.
    HitContext context = hit_context(c.context.kind, c.context.depth, cone, t, texture_tap(r.view, pixel, r.frame, r.seed, c.context.depth), c.context.feedback, c.context.weighed);
    if (!camera_sees(c.context.kind))
        context.mips = path_reference(r) ? MIPS_FINEST : LAYER ? MIPS_RESIDENT : MIPS_FINER;
    context.chance = pick_chance(pixel, r.frame, r.seed, c.context.depth);
    float3 positions[3] = h.corners();
    // An emitter's light is weighed by its triangle as light sampling reads it.
    HitTriangle traced;
    SurfaceHit sh = resolve_hit_traced<FeedbackSurface<S>, T, EMITTER>(r.scene, r.view, dir, h.instance_index(), uint(h.cluster_id()), h.primitive_index(), h.barycentrics(), positions, false, context, material, traced);
    // A layer's vertex says whether it lies on a surface a manifold walk crosses, which a ray its
    // transmission passes on may cross weighed against next-event estimation at the vertex before.
    bool face = false;
    if (LAYER && tracks_may())
        face = path_tracks(r) && sh.valid && walk_crosses(r, sh);
    if (!sh.valid)
    {
        uint4 w0 = load_coherent(at);
        store_coherent(at, uint4(w0.xyz, w0.w & ~(HOT_RAY | HOT_SHADOW | HOT_SHADOW_FAR | HOT_CAMERA)));
        return;
    }
    if (LAYER && may2(MAY2_THIN_DIELECTRICS) && is_window(payload))
    {
        BsdfParams p = sh.surface.bsdf;
        float exterior = asfloat(payload.y);
        float3 through = bsdf_thin_mirror(p) ? bsdf_straight_transmission(p, sh.surface.geometric_normal, dir, exterior) : float3(0.0);
        payload.xyz = asuint(through);
        return;
    }
    if (may2(MAY2_PIXEL_CHAINS) && c.context.depth <= 1 && from_view(r) && !replays_paths(r))
        count_traced_pixel(r.scene, h.instance_index(), pixel);
    float2 footprint = float2(cone_width(cone, t), cone.spread);
    PathVertex x;
    OnLayer on = { LayerVertex(), face };
    if (LAYER)
    {
        on.l = layer_vertex(r.view, sh, dir);
        x = on.l.x;
        // A camera ray's layer is what its pixel shows first, or where its path goes on past the
        // camera's segment.
        if (c.context.kind == HIT_PRIMARY)
            first_layer(r, slot, eye_distance(r.view, x));
        if (may3(MAY3_PRIORITIES) && passes_hidden(r, slot, at, on, dir, t, footprint, payload.x))
        {
            payload.y = 0;
            return;
        }
    }
    else
        x = hit_vertex(r.view, sh, dir);
    uint bits = payload.x;
    // Where an interior's real-time walk meets its surface from inside, the vertex there runs in
    // its callable, from what the surface resolved to.
    if (LAYER && may(MAY_SCATTERING) && (bits & PAYLOAD_EXIT) != 0)
    {
        payload.yz = walk_meets(r, slot, on, x, uint3(h.instance_index(), uint(h.cluster_id()), sh.part), payload, bent);
        return;
    }
    // Where a subsurface walk leaves, through the surface its last step met. A surface of a stage
    // without the subsurface lobe has none to let the walk out by: the path ends there.
    if (!LAYER && may(MAY_WALK) && !path_walks(LAYER) && (bits & PAYLOAD_EXIT) != 0)
    {
        uint4 w0 = load_coherent(at);
        store_coherent(at, uint4(0, 0, 0, w0.w & ~(HOT_RAY | HOT_SHADOW | HOT_SHADOW_FAR | HOT_CAMERA)));
        payload.y = 0;
        return;
    }
    bool exits = path_walks(LAYER) && (bits & PAYLOAD_EXIT) != 0;
    uint left = 0;
    float exterior = 0.0;
    if (exits)
        left = PAYLOAD_EXITS;
    else if (EMITTER)
    {
        HitLight emits = { no_emitter(), path_cold(r, slot), path_chain(r, slot) };
        if (any(sh.surface.bsdf.emission > 0.0))
            emits.emitter = emitter_hit_of(r.set, sh, traced, h.instance_index(), uint(h.cluster_id()));
        if (LAYER)
            left = path_vertex<M, 2, HitLight, OnLayer, true>(r, slot, at, x, dir, t, footprint, emits, on, payload, exterior);
        else
            left = surface_vertex<M, 2, HitLight>(r, slot, at, x, dir, t, footprint, emits, payload, exterior);
    }
    else if (LAYER)
        left = path_vertex<M, 2, NoLight, OnLayer, true>(r, slot, at, x, dir, t, footprint, NoLight(), on, payload, exterior);
    else
        left = surface_vertex<M, 2, NoLight>(r, slot, at, x, dir, t, footprint, NoLight(), payload, exterior);
    // The surface the vertex where a walk leaves takes: this one, where a walk leaves here, or
    // where one starts here, this one seen from the ray, for where it stops at its cap and the
    // point its steps count from.
    if (path_walks(LAYER) && (left & PAYLOAD_NEXT) != 0)
        store_exit(path_cold(r, slot), exit_vertex_of(x, dir, !exits));
    payload.y = left;
    // A layer's hit hands its shadow job's exterior to the raygen.
    if (LAYER && may(MAY_INTERIORS) && may2(MAY2_THIN_DIELECTRICS))
        payload.z = asuint(exterior);
}

// The vertex where an interior's real-time walk of `slot`'s path meets layer `on`'s surface `x`
// from inside, whose hit, on `met` (`WalkMeetCall.met`), was invoked with `input`, or its re-run
// where `bent`: what the callable of that vertex (`path_walk_meets`) hands back, whether the walk
// goes on and the IOR of the medium its shadow job lies in.
uint2 walk_meets(PathRoot r, uint slot, OnLayer on, PathVertex x, uint3 met, uint4 input, bool bent)
{
    WalkMeetCall c;
    c.p = on.params(r, x, path_cold(r, slot), true, c.exterior);
    c.normal = x.surface.normal;
    c.geometric_normal = x.surface.geometric_normal;
    c.next = bent ? 1 : 0;
    c.job_exterior = x.origin_scale;
    c.input = input;
    c.met = met;
    call(CALL_WALK_MEETS, c);
    return uint2(c.next, asuint(c.job_exterior));
}

// Stores in a path's cold words `cold` vertex `x`, where a subsurface walk leaves, as the G-buffer
// packs a surface.
void store_exit(uint4* cold, PathVertex x)
{
    GBufferWords w = encode_gsurface(x.surface, true);
    uint4* at = cold + cold_exit_word();
    store_coherent(at, asuint(float4(x.surface.position, x.origin_margin)));
    store_coherent(at + 1, w.a);
    store_coherent(at + 2, uint4(w.b, asuint(x.origin_scale), 0));
    store_coherent(at + 3, w.x);
    store_coherent(at + 4, w.y);
}

// The vertex where a subsurface walk of `slot`'s path leaves: what the callable of that vertex
// runs, on the surface its path's cold words hold (`store_exit`): the one the walk's last step met,
// or, `capped` where the walk stopped at its cap, the one it entered, which the vertex that started
// it left there and from which `capped_exit` finds the way out.
public void path_walk_exit<M : IMedium>(PathRoot r, uint slot, inout uint4 payload)
{
    bool capped = payload.x != 0;
    PathWords at = path_hot(r, slot);
    PathVertex x;
    {
        uint4* from = path_cold(r, slot) + cold_exit_word();
        float4 a = asfloat(load_coherent(from));
        uint4 b = load_coherent(from + 2);
        GBufferWords w;
        w.a = load_coherent(from + 1);
        w.b = b.xy;
        w.x = load_coherent(from + 3);
        w.y = load_coherent(from + 4);
        x = PathVertex();
        x.surface = decode_gsurface(w);
        x.surface.position = a.xyz;
        x.origin_margin = a.w;
        x.origin_scale = asfloat(b.z);
        x.view = x.surface.normal;
    }
    payload.y = path_exit_vertex<M>(r, slot, at, x, halves(load_coherent(at + 2).x), payload);
}

// Vertex `x` where a subsurface walk leaves, reached along `dir`: its normals face out, along the
// walk's last step, or, `capped` where the walk leaves by the surface it entered, along which `dir`
// reached it, against `dir`, the way it was seen from. There a vertex that leaves from the plane of
// the triangle seen lies on that plane, where the walk's medium starts, and its rays leave from
// where they did.
PathVertex exit_vertex_of(PathVertex x, float3 dir, bool capped)
{
    float3 out = capped ? -dir : dir;
    if (dot(x.surface.geometric_normal, out) < 0.0)
        flip_geometric_normal(x);
    float3 ng = x.surface.geometric_normal;
    if (capped)
    {
        SurfaceOrigin o = vertex_surface_origin(x);
        x.surface.position -= ng * o.plane;
        x.origin_margin = o.error;
    }
    x.surface.normal = dot(x.surface.normal, ng) < 0.0 ? -x.surface.normal : x.surface.normal;
    x.view = x.surface.normal;
    return x;
}

// The payload that asks a thin wall's hit for what it lets straight through, inside a medium of
// IOR `exterior`, for a ray whose cone is `cone`: its first word, which a trace never leaves 0, is 0.
public uint4 window_payload(float exterior, float2 cone)
{
    return uint4(0, asuint(exterior), asuint(cone.x), asuint(cone.y));
}

bool is_window(uint4 payload)
{
    return payload.x == 0;
}

// Whether a hit is invoked with a question its shader answers in place of running a vertex: a
// window's.
public bool is_question(uint4 payload)
{
    return payload.x == 0;
}

// Whether surface `sh` is one `r`'s manifold walks cross: of solid glass, whose material bounds an
// interior, that transmits, and not dispersive where the paths split by wavelength at one, whose
// rays then follow the hero's refraction alone.
bool walk_crosses(PathRoot r, SurfaceHit sh)
{
    BsdfParams p = sh.surface.bsdf;
    return crosses_interior(r.scene, sh.section) && (p.flags & BSDF_THIN_WALLED) == 0 && (1.0 - p.metalness) * p.transmission_weight > 0.0
        && !(path_disperses(r) && disperses(r.scene, sh.section));
}

// The face step of a face question's hit on surface `sh` of `slot`'s path along `dir`, a surface a
// walk crosses (`walk_crosses`), which changes about the hit as `change` says: what the manifold
// callable answers.
uint4 face_step(PathRoot r, uint slot, SurfaceHit sh, float3 dir, SurfaceChange change)
{
    GSurface g = sh.surface;
    SurfaceOrigin o = surface_origin(g.position, g.position - dir * sh.depth_offset, g.geometric_normal, gsurface_origin(g), sh.geometric_error, sh.origin_scale);
    if (may2(MAY2_MEDIUM_TEXTURES) && (r.scene.materials[sh.section].flags & MATERIAL_MEDIUM_TEXTURED) != 0)
        store_coherent(path_manifold(r, slot) + WALK_MEDIUM, asuint(g.medium_point));
    FaceCall f = face_call(g, sh.section, change, o);
    call(CALL_MANIFOLD_FACE, f);
    return f.normal;
}

// Writes into the record of `slot`'s view path that its first vertex is a layer `distance` m from
// the eye, and for a lens's camera ray, which the layer guides did not trace, that the pixel's
// camera segment ends there.
void first_layer(PathRoot r, uint slot, float distance)
{
    if (!from_view(r))
        return;
    uint4* record = path_record(r, slot);
    StoredViewLights lights = reinterpret<StoredViewLights>(load_coherent(record));
    lights.first_distance = distance;
    store_coherent(record, reinterpret<uint4>(lights));
    if (thin_lens(r))
    {
        uint2 pixel = slot_pixel(r, slot);
        r.layers[pixel.y * r.gbuffer.extent.x + pixel.x].medium_end = distance;
    }
}

// The first vertex of `slot`'s path, on the G-buffer's surface of its pixel: the raster's
// surface, which the scene's ray tracing geometry need not hold, so no ray finds it. The callable
// a path starts with.
public void path_first<M : IMedium>(PathRoot r, uint slot, inout uint4 payload)
{
    PathWords at = path_hot(r, slot);
    uint2 pixel = slot_pixel(r, slot);
    PathVertex x;
    if (!gbuffer_vertex(r.scene, r.view, r.gbuffer, pixel, x))
    {
        uint4 w0 = load_coherent(at);
        store_coherent(at, uint4(w0.xyz, w0.w & ~(HOT_RAY | HOT_SHADOW | HOT_SHADOW_FAR | HOT_CAMERA)));
        return;
    }
    RayCone cone = camera_cone(r.view);
    float distance = eye_distance(r.view, x);
    float2 footprint = float2(cone_width(cone, distance), cone.spread);
    // A path behind layers marks its offset word: the camera ray's media are the layer chain's.
    // A re-run of the vertex for its bent job's light reads none of them.
    uint4 w2 = load_coherent(at + 2);
    bool behind = w2.z != 0;
    if (!(may2(MAY2_MANIFOLDS) && payload.y == PAYLOAD_BENT))
        store_coherent(at + 2, uint4(w2.xy, 0, w2.w));
    float exterior;
    float t = behind ? 0.0 : distance;
    payload.y = surface_vertex<M, 1, GBufferLight>(r, slot, at, x, -x.view, t, footprint, GBufferLight(), payload, exterior);
    // Where the walk the vertex starts stops at its cap it leaves here, and its steps count from
    // here.
    if (path_walks(false) && (payload.y & PAYLOAD_NEXT) == PAYLOAD_WALKS)
        store_exit(path_cold(r, slot), exit_vertex_of(x, -x.view, true));
}

// A debug view of the first vertex alone (`first_vertex_mode`) of `slot`'s pixel, through surface
// `S`: what the callable that every pixel of such a view calls in place of a path writes.
public void path_first_view<S : ISurfaces>(PathRoot r, uint slot)
{
    uint2 pixel = slot_pixel(r, slot);
    Sampler rng = path_sampler(r, pixel);
    first_vertex_view<S>(r, pixel, rng);
}

// Adds to a view path's record that light `id` gave it `contribution` of luminance.
public void path_feedback(PathRoot r, uint slot, uint id, float contribution)
{
    if (!from_view(r) || companion_launch(r) || !view_light_counts(contribution))
        return;
    uint4* record = path_record(r, slot);
    StoredViewLights v = reinterpret<StoredViewLights>(load_coherent(record));
    view_light(v, id, contribution);
    store_coherent(record, reinterpret<uint4>(v));
}

// Whether the root's paths take the environment by their rays alone (`LIGHT_ENVIRONMENT_BY_RAYS`).
bool environment_by_rays(PathRoot r)
{
    return path_reference(r) && (r.light_flags & LIGHT_ENVIRONMENT_BY_RAYS) != 0;
}

// The linked environment's exact radiance along unit `dir`, a draw of its reference radiance from
// `seed`, in the sky callable (`path_sky`).
public float3 sky_call(float3 dir, uint seed)
{
    Payload p;
    p.words = uint4(asuint(dir), seed);
    call(CALL_SKY, p);
    return asfloat(p.words.xyz);
}

// The sky callable: the linked environment `E`'s reference radiance along the direction in
// `words.xyz` from the view's eye, drawn from the seed in `words.w`, with the scene's domes; the
// radiance in `words.xyz`.
public void path_sky<E : IEnvironment>(PathRoot r, inout uint4 words)
{
    float3 dir = asfloat(words.xyz);
    float3 l = E.reference_radiance(r.set.scene.environment, dir, r.view.eye_render.xyz, words.w) + scene_domes(r.set.scene, dir);
    words = uint4(asuint(l), 0);
}

// What `slot`'s path ray that met nothing adds: the environment along it and the directional
// lights' discs, each weighed against next-event estimation at the vertex the ray left. A ray
// tracked past the surfaces of solid glass (`PDF_TRACKED`) takes a disc whole, its last surface
// having taken no directional light through itself, but none where an estimate at the vertex
// before them owns its light (`owned`, as its raygen's check says), which takes it whole, nor where
// this launch can't ask that, which leaves the light for the path to run again (`leave_light`).
//
// The reference's environment is its exact radiance, a draw in the sky callable that the raygen
// makes once the miss returns (`path_sky_after_miss`), so the miss calls nothing and keeps no
// manifold words: the miss returns what that radiance is weighed by, the path's throughput there by its
// weight against next-event estimation, with SKY_PENDING in w. It returns zeros where the
// environment adds nothing.
public uint4 path_miss<M : IMedium, E : IEnvironment>(PathRoot r, uint slot, bool owned)
{
    uint4 pending = uint4(0);
    PathWords at = path_hot(r, slot);
    PathHot p = load_hot(at);
    if ((may_scatter() && (p.flags & HOT_MEDIUM) != 0) || (any_side_may() && (p.flags & HOT_ANY_SIDE) != 0))
        p.normal = float3(0.0);
    LightSetGpu* set = r.set;
    ModeCounts mode = mode_counts(r);
    bool camera = (p.flags & HOT_CAMERA) != 0;
    // A ray inside an interior passes its medium to the end.
    if (may(MAY_INTERIORS) && (p.flags & HOT_INTERIOR) != 0)
        p.throughput *= beer(interior_sigma(path_cold(r, slot)), positive_infinity());
    p.flags &= ~(HOT_RAY | HOT_SHADOW | HOT_SHADOW_FAR | HOT_CAMERA);
    bool tracked = false;
    float3 replayed = float3(0.0);
    if (tracks_may())
    {
        tracked = p.pdf <= PDF_TRACKED;
        p.pdf = ray_density(p.pdf);
    }
    if ((p.flags & HOT_COUNTED) != 0 && (mode.count_bsdf || camera))
    {
        bool weigh = !mode.one_technique && p.pdf > 0.0;
        // A ray whose vertex's next-event estimation took the lights meets them for nothing.
        bool lit = (may(MAY_SCATTERING) && p.pdf == PDF_LIT) || (tracks_may() && meets_no_disc(p.pdf));
        float weight = 1.0;
        if (weigh && !environment_by_rays(r))
        {
            LocalLights* local = nullptr;
            if (may(MAY_LOCAL) && ran_local(p.run))
                local = pixel_local_lights(r, slot_pixel(r, slot));
            weight = mis_balance(p.pdf, abs(p.run) * nee_environment_pdf(set, local, p.normal, p.dir));
        }
        // The camera sees the environment itself; every other ray the map its light is drawn from.
        float3 e = float3(0.0);
        if (path_reference(r))
            pending = uint4(asuint(p.throughput * weight), SKY_PENDING);
        else
        {
            e = weight * (camera ? E.radiance(set.scene.environment, p.dir, r.view.eye_render.xyz, sky_jitter(r, slot_pixel(r, slot))) + scene_domes(set.scene, p.dir) : environment_map(set.environment, p.dir));
            path_feedback(r, slot, feedback_environment(set), luminance_rec2020(p.throughput * e));
        }
        if (may(MAY_DIRECTIONAL))
        {
            // Past chain vertices the photons own a directional light's, but where a manifold
            // estimate owns it.
            float3 own = float3(1.0);
            if (path_caustics(r) && !camera)
                own = load_chain(path_chain(r, slot), false).owned();
            for (uint k = 0; k < set.directional_count; k++)
            {
                uint id = set.directional_ids[k];
                float3 d = directional_disc<M>(set, id, p.origin, p.dir, camera && !path_flies(r), path_flies(r));
                if (!any(d > 0.0) || lit)
                    continue;
                float pdf = p.pdf;
                float run = abs(p.run);
                float3 normal = p.normal;
                bool weighs = weigh;
                float3 kept = own;
                if (tracks_may())
                {
                    // An estimate that owns the light takes it whole, and the ray none. A path that
                    // can't ask leaves it.
                    if (tracked)
                    {
                        weighs = false;
                        bool asks = path_manifolds(r);
                        if (!asks && any(own > 0.0))
                            leave_light(r, slot);
                        if (owned || !asks)
                            kept = float3(0.0);
                    }
                }
                float3 disc = d * kept * (weighs ? mis_balance(pdf, run * nee_directional_pdf(set, normal, id, p.dir)) : 1.0);
                e += disc;
                if (may2(MAY2_MANIFOLDS) && tracked)
                    replayed += disc;
            }
        }
        p.radiance += p.throughput * e;
        if (may2(MAY2_MANIFOLDS) && any(replayed > 0.0))
            add_replayed(r, slot, p.throughput * replayed);
    }
    store_coherent(at, uint4(asuint(p.origin), p.flags));
    // The reference sky draw reads the direction after the miss packs it again.
    if (may(MAY_REFERENCE) && (pending.w & SKY_PENDING) != 0)
        store_coherent(at + 1, uint4(oct_encode_snorm16(p.dir), 0, 0, 0));
    store_coherent(at + 3, uint4(asuint(p.radiance), asuint(p.pdf)));
    return pending;
}

// Whether a path ray from `o` with the hot flags `flags` sees splats flattened, as a lens's camera rays
// do, and how far it starts `from` the eye there, m.
public bool splats_flat(PathRoot r, uint flags, float3 o, out float from)
{
    // A pinhole's ray starts past the eye, and a lens's at the point that sees along it.
    from = r.aperture_radius > 0.0 ? 0.0 : length(o - r.view.eye_render.xyz);
    return lens_paths(r) && (flags & HOT_CAMERA) != 0;
}

// What `slot`'s path ray adds that stopped at a splat, hit `h`: all of the splat's light, which light
// sampling never draws. The path ends there.
public void path_splat<M : IMedium>(PathRoot r, uint slot, inout uint4 payload, RayBuiltIns h)
{
    PathWords at = path_hot(r, slot);
    uint4 w0 = load_coherent(at);
    uint flags = w0.w;
    bool camera = (flags & HOT_CAMERA) != 0;
    uint entry;
    if ((flags & HOT_COUNTED) != 0 && (camera || mode_counts(r).count_bsdf) && hit_producer(r.scene, h.instance_index(), entry))
    {
        ProducerBatch b = r.scene.batches[entry];
        RayDesc ray = { h.world_origin(), h.t_min(), h.world_direction(), positive_infinity() };
        float from;
        bool flat = splats_flat(r, flags, ray.Origin, from);
        float3 light = b.splat_nits * splat_blend(splat_search(r.scene, r.view, ray.Origin, ray.Direction, flat, from), entry, h.instance_index(), h.primitive_index(), h.t(), ray, h.object_origin());
        light *= hot_throughput(load_coherent(at + 1));
        // As `path_vertex` takes the medium along the ray.
        if (!(may_any(MAY_SCATTERING | MAY_MEDIUM) && (payload.x & PAYLOAD_WEIGHED) != 0))
        {
            float3 dir = h.world_direction();
            if (may(MAY_INTERIORS) && (flags & HOT_INTERIOR) != 0)
                light *= beer(interior_sigma(path_cold(r, slot)), inside_length(at, dir, h.t()));
            else if (!camera)
                light *= clear_transmittance<M>(r.scene.medium, asfloat(w0.xyz), dir, h.t(), path_flies(r));
        }
        float4 gathered = asfloat(load_coherent(at + 3));
        store_coherent(at + 3, asuint(float4(gathered.xyz + light, gathered.w)));
    }
    store_coherent(at, uint4(w0.xyz, flags & ~(HOT_RAY | HOT_SHADOW | HOT_SHADOW_FAR | HOT_CAMERA)));
    payload = uint4(0);
}

// `path_miss`'s mark of a reference's miss whose environment the raygen draws.
static const uint SKY_PENDING = 1;

// After the miss of `slot`'s path in hot words `at`, which returned `words`: the environment's
// exact radiance along its ray, drawn in the sky callable and weighed as the miss says.
public void path_sky_after_miss(PathRoot r, uint slot, PathWords at, uint4 words)
{
    if (!path_reference(r) || (words.w & SKY_PENDING) == 0)
        return;
    uint4 w0 = load_coherent(at);
    Sampler rng = path_sampler(r, slot_pixel(r, slot));
    rng.dimension = w0.w >> HOT_DIMENSION_SHIFT;
    float3 sky = sky_call(oct_decode_snorm16(load_coherent(at + 1).x), rng.next_bits());
    float4 w3 = asfloat(load_coherent(at + 3));
    store_coherent(at + 3, asuint(float4(w3.xyz + asfloat(words.xyz) * sky, w3.w)));
}

// The bit of a path ray's cover word (`path_payload`) its any-hit shaders set where it met a
// particle or a sphere or rect light's proxy, in front of the nearest hit traversal had found by
// then: the raygen takes what lies in front of the ray's hit in a callable for those rays alone.
// The raygen clears it before the hit's shader reads the word.
public static const uint FRONT_MET = 1 << COVER_FRONT_SHIFT;

// The any-hit of a path ray at a particle or a light's proxy, which its mask takes: it marks the
// payload and lets the ray go on.
public void path_front_met(inout uint4 payload)
{
    payload.x |= FRONT_MET;
}

// Where the path ray from `origin` along unit `dir` between `t_min` and `t_max` meets the sphere or
// rect light whose proxy is instance `instance_index`, in `t`, where the light sends any light
// toward it: what its intersection shader reports.
public bool path_light_box(PathRoot r, uint instance_index, float3 origin, float3 dir, float t_min, float t_max, out float t)
{
    t = 0.0;
    uint id = instance_index - r.scene.light_base;
    float3 radiance;
    return id < r.scene.light_capacity && light_proxy_hit(r.set, id, origin, dir, t_max, t, radiance) && t >= t_min && any(radiance > 0.0);
}

// Whether a path may scatter along its ray from `origin` in an interior that scatters, of extinction
// `sigma_t`. An update path takes its transmittance alone where the world cache's cells can't
// resolve its light (`cache_medium_resolves`).
public bool path_scatters(PathRoot r, float3 sigma_t, float3 origin)
{
    return !from_update(r) || cache_medium_resolves(r.cache, r.scene, origin, sigma_t);
}

// Where a ray inside an interior's medium of extinction `sigma_t` scatters, by `rng`: a free flight
// by one channel's extinction, the channel picked uniformly, along the ray's stretch in the medium.
// The raygen draws it for the ray's segment, and the callable of what the ray meets in front of its
// hit draws it again, alike, for where the segment ends.
[ForceInline]
public float free_flight(float3 sigma_t, inout Sampler rng)
{
    float u_channel = rng.next();
    float u_distance = rng.next();
    float sigma = sigma_t[min(uint(u_channel * 3.0), 2u)];
    return sigma > 0.0 ? -log(1.0 - u_distance) / sigma : positive_infinity();
}

// What a path's ray sees of a layer in front of its hit (`PathEmission`): the layer's light through
// the medium up to it, as the hit takes its own. Inside an interior's medium (`inside`) that is the
// interior's, and where the ray's draw of where it scatters ends it (`drawn`) its light is over the
// chance the draw reaches the layer, which the channels' mean transmittance gives; the ray's hot
// words `at` keep where its stretch in the medium starts. Elsewhere it is the linked medium `M`'s.
struct FrontLayers<S : ISurfaces, M : IMedium> : ITranslucent
{
    PathEmission<S> emission;
    uint64_t medium;
    bool inside;
    bool drawn;
    float3 sigma_t;
    PathWords at;
    bool flies;

    float4 layer(inout Candidate c)
    {
        float4 l = emission.layer(c);
        if (!inside)
            return float4(l.rgb * clear_transmittance<M>(medium, emission.origin, emission.dir, c.t, flies), l.a);
        float3 tr = beer(sigma_t, inside_length(at, emission.dir, c.t));
        return float4(l.rgb * (drawn ? tr / dot(tr, float3(1.0 / 3.0)) : tr), l.a);
    }

    bool accept(Candidate c)
    {
        return false;
    }
}

// How the callable of what a path's ray meets along its way to its hit takes the linked medium
// there: it leaves it to the hit's vertex, which takes its transmittance alone; it marches its
// in-scatter; or it marches that through the view's froxels, as for a ray that left a layer, a
// scatter or a walk's way out or that the camera sees along, which was drawn to march
// (`inscatter_chance`), and weighs the light by its chance. A sparse path that ends at its hit takes
// the transmittance here in the vertex's place.
public static const uint MARCH_NONE = 0;
public static const uint MARCH_PLAIN = 1;
public static const uint MARCH_FROXELS = 2;
public static const uint MARCH_TRANSMIT = 3;
// The ray met nothing: what geometry blocks of the medium's light comes out of the environment,
// which holds that light as if nothing did (`sky_blocked`).
public static const uint MARCH_SKY = 4;

// How often the light MARCH_SKY takes out may have scattered on its way (`sky_blocked`).
static const uint SKY_SCATTERS = 2;
static const uint REFERENCE_SKY_SCATTERS = 32;

// The callable that takes what `slot`'s path ray meets on its way to its hit `t` m along it: under
// instance mask `mask`, 0 for none, particles, each a layer of its emission at its opacity, and the
// proxies of sphere and rect lights, layers that only emit, in depth order; and the linked medium
// as `march` (MARCH_*) says. What the layers emit
// toward a ray whose light counts adds to the path's radiance, and what they cover leaves its
// throughput; the medium's in-scatter in front of a layer is not covered by it. A view path's ray
// inside a medium that scatters ends where the raygen's draw for its segment (`free_flight`) says
// it scatters, if that falls before its hit. Whether the path still carries light. A ray tracked
// past an ideal surface takes the sphere and rect lights the walks' stage decided (`lights_only`
// for a round of them before the last, which adds their light alone and leaves the path as it is).
public bool path_front<S : ISurfaces, M : IMedium, E : IEnvironment>(PathRoot r, uint slot, float t, uint mask, bool view, uint march, bool lights_only)
{
    PathWords at = path_hot(r, slot);
    uint4 w0 = load_coherent(at);
    uint4 w1 = load_coherent(at + 1);
    float4 w3 = asfloat(load_coherent(at + 3));
    uint flags = w0.w;
    float3 origin = asfloat(w0.xyz);
    float3 dir = oct_decode_snorm16(w1.x);
    // Only walks through solid glass decide a ray's lights in rounds.
    lights_only = may(MAY_LOCAL_LIGHTS) && may2(MAY2_MANIFOLDS) && lights_only;
    float4 layers = float4(0.0);
    LayerCover cover = uncovered();
    if (may_any(MAY_PARTICLES | MAY_LOCAL_LIGHTS) && mask != 0)
    {
        bool inside = may(MAY_INTERIORS) && (flags & HOT_INTERIOR) != 0;
        float3 sigma_t = float3(0.0);
        float end = t;
        bool drawn = false;
        if (inside)
        {
            uint4* cold = path_cold(r, slot);
            sigma_t = interior_sigma(cold);
            if (may(MAY_SCATTERING) && (view || from_update(r)) && any(asfloat(load_coherent(cold + cold_scatter_word())).xyz > 0.0) && path_scatters(r, sigma_t, origin))
            {
                drawn = true;
                float span = inside_length(at, oct_decode_snorm16(w1.x), t);
                Sampler rng = path_sampler(r, slot_pixel(r, slot));
                rng.dimension = flags >> HOT_DIMENSION_SHIFT;
                float sampled = free_flight(sigma_t, rng);
                if (sampled < span)
                    end = max(sampled - (span - t), 0.0);
            }
        }
        ModeCounts mode = mode_counts(r);
        // A ray ideal windows passed on measures the light from where its vertex left.
        float3 from = origin;
        if (may2(MAY2_THIN_DIELECTRICS) && (flags & HOT_WINDOW) != 0)
            from = asfloat(load_coherent(path_cold(r, slot) + cold_from_word()).xyz);
        float run = halves(w1.w).y;
        // A ray whose vertex's next-event estimation took the lights meets what light sampling draws
        // for nothing.
        bool lit = may(MAY_SCATTERING) && w3.w == PDF_LIT;
        bool adds = mode.count_bsdf && (flags & HOT_COUNTED) != 0;
        // Past chain vertices the photons own what light sampling draws.
        float3 own = float3(lit ? 0.0 : 1.0);
        if (path_caustics(r) && adds && !lit)
            own = load_chain(path_chain(r, slot), false).owned();
        float density = w3.w;
        bool tracked = false;
        uint4* owned = nullptr;
        float2 decided = float2(0.0, positive_infinity());
        if (tracks_may())
        {
            // One that meets no disc is taken as one the walks decided it for, and so is a tracked
            // one that can't ask, which leaves its lights (`leave_light`).
            bool no_disc = meets_no_disc(density) || (density <= PDF_TRACKED && !path_manifolds(r));
            tracked = may(MAY_LOCAL_LIGHTS) && (no_disc || density <= PDF_TRACKED);
            if (no_disc)
                decided.x = positive_infinity();
            else if (tracked)
            {
                owned = path_manifold(r, slot) + MANIFOLD_BENT_WORD;
                decided = asfloat(load_coherent(path_manifold(r, slot) + MANIFOLD_CHECK_WORD).zw);
            }
            density = ray_density(density);
        }
        LocalLights* local = nullptr;
        if (may(MAY_LOCAL) && ran_local(run))
            local = pixel_local_lights(r, slot_pixel(r, slot));
        PathEmission<S> pe = { r.scene, r.set, local, origin, dir, from, left_normal(flags, w1), mode.one_technique ? 0.0 : density, abs(run), end, own, adds, tracked, owned, decided.x, decided.y, lights_only };
        FrontLayers<S, M> f = { pe, r.scene.medium, inside, drawn, sigma_t, at, path_flies(r) };
        trace_resolve_translucent(scene_traced(r.scene), path_ray(origin, dir, end), mask, RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, f, PARTICLE_CANDIDATES, layers, cover);
    }
    float3 throughput = hot_throughput(w1);
    w3.xyz += throughput * layers.rgb;
    if (lights_only)
    {
        store_coherent(at + 3, asuint(w3));
        add_replayed(r, slot, throughput * layers.rgb);
        return true;
    }
    if (may2(MAY2_SPARSE_PATHS) && march == MARCH_TRANSMIT)
        throughput *= clear_transmittance<M>(r.scene.medium, origin, dir, t);
    else if (may(MAY_MEDIUM) && march == MARCH_SKY)
    {
        // Where the miss adds the environment (`path_miss`).
        if ((flags & HOT_COUNTED) != 0 && (mode_counts(r).count_bsdf || (flags & HOT_CAMERA) != 0))
        {
            Sampler rng = path_sampler(r, slot_pixel(r, slot));
            rng.dimension = flags >> HOT_DIMENSION_SHIFT;
            // Past the draw the sky's own takes (`path_sky_after_miss`).
            rng.next_bits();
            bool reference = path_reference(r);
            float range = reference ? positive_infinity() : r.froxels.shadow_range;
            uint scatters = reference ? REFERENCE_SKY_SCATTERS : SKY_SCATTERS;
            w3.xyz -= throughput * (1.0 - layers.a) * sky_blocked<S, M, E>(r.view, r.set, origin, dir, range, r.segment_steps, scatters, path_flies(r), rng);
        }
    }
    else if (may(MAY_MEDIUM) && march != MARCH_NONE)
    {
        // The march's jitter is the first draw of the hit's vertex, which takes none of the medium.
        Sampler rng = path_sampler(r, slot_pixel(r, slot));
        rng.dimension = flags >> HOT_DIMENSION_SHIFT;
        float2 u = rng.next2();
        float3 through;
        float3 e;
        if (march != MARCH_PLAIN && has_froxels(r))
            e = froxel_segment_inscatter<S, M>(r.froxels, r.view, r.set, origin, dir, t, r.segment_steps, u, cover, through);
        else
            e = segment_inscatter<M>(r.set, origin, dir, t, r.segment_steps, u.x, cover, through);
        if (march == MARCH_FROXELS)
            e /= inscatter_chance(through);
        if ((flags & HOT_COUNTED) != 0)
            w3.xyz += throughput * e;
        throughput *= through;
    }
    throughput *= 1.0 - layers.a;
    store_coherent(at + 1, uint4(w1.xy, as_halves(throughput.xy), as_halves(float2(throughput.z, halves(w1.w).y))));
    store_coherent(at + 3, asuint(w3));
    return carries(throughput);
}

// What the medium proxies with a volume along a shadow ray from `origin` up to `t_max` let through,
// each by its march (`proxy_volume`); a proxy without one took Beer's law in the ray's any-hit.
struct ProxyVolumes : ICandidate
{
    SceneRoot* scene;
    ViewConstants* view;
    float3 origin;
    float t_max;

    bool positions(Candidate c)
    {
        return false;
    }

    [mutating]
    float3 transmittance(Candidate c, out bool counted)
    {
        counted = false;
        float3 beer;
        MediumProxyGpu p;
        float t0, t1;
        if (c.triangle || proxy_unmarched(scene, c, t_max, beer, p, t0, t1))
            return float3(1.0);
        return proxy_volume(scene, p, c.instance_index, c.primitive_index, origin, c.object_origin, c.object_direction, t0, t1, ray_sample(scene, view));
    }
}

// What a shadow ray hands the callable that marches the medium proxies with a volume it passed
// (SHADOW_VOLUME): its origin and reach, and its unit direction. The callable hands back what they
// let through in the first word.
public struct ProxyMarch
{
    uint4 ray;
    uint4 dir;
}

// That callable's body: the marches of the proxies along the ray, by a ray query over them alone.
public void path_proxy_march(PathRoot r, inout ProxyMarch m)
{
    float3 origin = asfloat(m.ray.xyz);
    float t_max = asfloat(m.ray.w);
    ProxyVolumes v = { r.scene, r.view, origin, t_max };
    bool overflow;
    float3 through = trace_transmittance(scene_traced(r.scene), path_ray(origin, asfloat(m.dir.xyz), t_max), MASK_MEDIUM, RAY_FLAG_NONE, v, 0, overflow);
    m.ray.xyz = asuint(through);
}

// What `slot`'s shadow ray that met nothing adds, for the job of light word `word`: `added`, its
// light times what the candidates along it let through.
public void path_shadow_add(PathRoot r, uint slot, uint word, float3 added)
{
    PathWords at = path_hot(r, slot);
    float4 radiance = asfloat(load_coherent(at + 3));
    radiance.xyz += added;
    store_coherent(at + 3, asuint(radiance));
    uint light = job_light_id(word);
    if (first_directional_job(word))
        directional_feedback(r, slot, any(added > 0.0));
    else if (light < MANIFOLD_JOB_CHECK)
        path_feedback(r, slot, light, luminance_rec2020(added));
}

// What `slot`'s shadow ray that something opaque blocked tells later frames, for the job of light
// word `word`.
public void path_shadow_blocked(PathRoot r, uint slot, uint word)
{
    // The first run of a path that runs again told them.
    if (replays_paths(r))
        return;
    if (first_directional_job(word))
        directional_feedback(r, slot, false);
    else if (may(MAY_FIRST_LIGHTS) && job_light_id(word) != word)
        drop_kept_light(r, slot_pixel(r, slot));
}

// Writes into a view path's record that its first vertex took a directional light, and whether
// the light reached it: of the layers and the surface behind them that the path met before its
// first scatter, the last to take one speaks.
void directional_feedback(PathRoot r, uint slot, bool reached)
{
    if (!from_view(r) || companion_launch(r))
        return;
    uint4* record = path_record(r, slot);
    StoredViewLights v = reinterpret<StoredViewLights>(load_coherent(record));
    v.state = (v.state & ~FED_BITS) | FED_DIRECTIONAL | (reached ? FED_SEEN : 0);
    store_coherent(record, reinterpret<uint4>(v));
}

// Empties the reservoir light reuse keeps for `pixel` (`Reservoir`), whose sample a shadow ray
// found blocked: a sample that brings its pixel nothing. Its confidence stands, as the samples
// behind it were drawn.
void drop_kept_light(PathRoot r, uint2 pixel)
{
    kept_reservoirs(r.first_lights, r.gbuffer.extent)[pixel.y * r.width + pixel.x].weight = 0.0;
}
