// What a path holds between its shaders: PATH_HOT_WORDS words of 16 bytes of its slot
// (`PathWords`), packed, of which every shader of the common path loads and stores what it needs.
//
// A path's ray, its throughput and its pending shadow job are all a hit's shader leaves for the
// raygen: the raygen holds the slot's address across a trace or an invoke and nothing of the path.
// What only some paths need (the interiors a path lies in, a manifold walk, wavelengths, a walk)
// lives in cold parts of the slot that the shaders of those features load, by the hot flags.
module state;

import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.pipeline;
import orr_lighting.spectrum;
import orr_lighting.specialize;
import orr_lighting.interiors;

// The budget of the common path: what a plain ray pays whatever else its pipeline links.
// A path's hot state.
[Host] public static const uint PATH_HOT_WORDS = 6;
// Cold words start with the interior list, its extinction beside the layer count, and the
// origin a ray keeps through ideal windows. A scattering interior adds its coefficients and
// the point, normal and SurfaceOrigin of the surface the path entered through, or of the way
// out of a walk there that stopped at its cap.
// Only textured media need each entry's two UV sets. The list's ids always come first.
[Host] public static const uint INTERIOR_POINT_WORDS = INTERIOR_ENTRIES;
public uint interior_point_words() { return may2(MAY2_MEDIUM_TEXTURES) ? INTERIOR_POINT_WORDS : 0; }
public uint interior_list_words() { return 1 + interior_point_words(); }
public uint cold_from_word() { return interior_list_words() + 1; }
[Host] public static const uint COLD_BASE_WORDS = 3;
public uint cold_scatter_word() { return COLD_BASE_WORDS + interior_point_words(); }
public uint cold_entered_word() { return cold_scatter_word() + 1; }
[Host] public static const uint COLD_MEDIUM_WORDS = COLD_BASE_WORDS + 3;

// Both walks keep their starting state in four words. A subsurface walk then keeps the
// surface it entered until its last hit, or its way out at its cap, replaces it with the surface
// where it leaves.
public uint cold_walk_word() { return interior_point_words() + (may(MAY_SCATTERING) ? COLD_MEDIUM_WORDS : COLD_BASE_WORDS); }
public uint cold_exit_word() { return cold_walk_word() + 4; }
[Host] public static const uint COLD_SUBSURFACE_WORDS = 4 + 5;
// An interior's walk, which no subsurface walk's way out runs beside, keeps the direction its last
// scatter was reached along in the first of those words, and where its real-time walk meets its
// surface, the length of the step there in the last lane, -1 where no scatter started it, and in
// the next word the path's throughput over the chance of that step (`walk_unattenuated`) with the
// step's length.
public uint cold_into_word() { return cold_exit_word(); }
public uint cold_step_word() { return cold_into_word() + 1; }
// What its draw there did, for a re-run that weighs the light of the job a manifold walk bent.
public uint cold_draw_word() { return cold_step_word() + 1; }
[Host] public static const uint COLD_SCATTERING_WORDS = 4 + 3;

public uint path_cold_words()
{
    if (may(MAY_WALK))
        return cold_walk_word() + COLD_SUBSURFACE_WORDS;
    return cold_walk_word() + (may(MAY_SCATTERING) ? COLD_SCATTERING_WORDS : 0);
}
[Host] static const uint PATH_HOT_BYTES = 16 * PATH_HOT_WORDS;
// The words a path keeps where a directional light may reach it through the surfaces of solid
// dielectrics (`MAY2_MANIFOLDS`), apart from its cold ones, for manifold next-event estimation
// (`orr_lighting.path.manifold`): the interior list a job's walk starts in, which the vertex that
// left the job gives where it keeps one of its own (`MANIFOLD_LIST_WORD`); the surface point the
// walk's first leg leaves, with where its list is (`MANIFOLD_FROM_WORD`, `MANIFOLD_LIST_*`); what
// the walk let through, with the density of the light's direction at the vertex times what its solve
// counts for (`MANIFOLD_THROUGH_WORD`, `roulette_weight`), or for a check's walk the start of the chain it checks; that
// direction, with the start of the walk its solve last accepted (`MANIFOLD_BEND_WORD`, WALK_ACCEPTED), or
// with the density of a chain that a walk that weighs nothing converged on; what
// weighs the job's light again at its bent direction, as the vertex that left the job keeps it
// (`MANIFOLD_BENT_WORD`, four words, the last lane of the fourth the IOR of the interior a walk
// starts in, `MANIFOLD_START_IOR`, and for a check's walk the first lane the probability of
// next-event estimation at the vertex it asks of, `MANIFOLD_START_NEE`); the track of the surfaces a path's ray or a photon crossed
// since its vertex last scattered (`MANIFOLD_TRACK_WORD`, five words); and the state of the walk
// in progress (`MANIFOLD_WALK_WORD`). The two variable-length lists come last.
public static const uint MANIFOLD_BENT_WORD = 0;
public static const uint MANIFOLD_START_IOR = MANIFOLD_BENT_WORD + 3;
public static const uint MANIFOLD_START_NEE = MANIFOLD_BENT_WORD + 3;
public static const uint MANIFOLD_FROM_WORD = 4;
public static const uint MANIFOLD_THROUGH_WORD = 5;
public static const uint MANIFOLD_BEND_WORD = 6;
public static const uint MANIFOLD_TRACK_WORD = 7;
public static const uint MANIFOLD_TRACK_WORDS = 5;
public static const uint MANIFOLD_WALK_WORD = MANIFOLD_TRACK_WORD + MANIFOLD_TRACK_WORDS;
public static const uint MANIFOLD_LIST_WORD = MANIFOLD_WALK_WORD + 10;
public uint walk_list_word() { return MANIFOLD_LIST_WORD + interior_list_words(); }
[Host] public static const uint MANIFOLD_BASE_WORDS = MANIFOLD_LIST_WORD + 2;
public uint path_manifold_words() { return MANIFOLD_BASE_WORDS + 2 * interior_point_words(); }
// Where a walk's list is, in the last lane of its from word: the job's own list, the path's cold
// list, that list out of the interior a walk of the path's goes through, whose material its walk
// words keep (a meeting's job lies outside it), or the cold list back across the surfaces the
// path's track crossed: the list where the track started.
public static const uint MANIFOLD_LIST_JOB = 0;
public static const uint MANIFOLD_LIST_COLD = 1;
public static const uint MANIFOLD_LIST_COLD_OUT = 2;
public static const uint MANIFOLD_LIST_TRACK = 3;
// An empty list: the job lies outside every interior.
public static const uint MANIFOLD_LIST_NONE = 4;
// The job's own list across the surface of its layer's vertex, which its light comes through:
// the section material in the last lane of the job's light word, with MANIFOLD_ENTERS where the
// walk enters it, and what its medium reads where the walk enters in the walk's medium word. The
// walk crosses it first (`settle_list`).
public static const uint MANIFOLD_LIST_PAST = 5;
public static const uint MANIFOLD_ENTERS = 0x80000000u;
public static const uint MANIFOLD_LIST_MASK = 7;
// Above them, the id of the sphere, point or rect light whose point a walk's target is.
public static const uint MANIFOLD_LIGHT_SHIFT = 3;
// The light words (NO_LIGHT less one and two) of a directional job whose vertex left the words
// that weigh its light again where it bends: one whose ray starts inside an interior, which takes
// no light where it leaves that interior through none of its surfaces, and one whose ray starts
// outside every interior.
public static const uint MANIFOLD_JOB_INSIDE = 0xfffffffeu;
public static const uint MANIFOLD_JOB_OUTSIDE = 0xfffffffdu;
// The light word of a job toward a sphere, point or rect light that a layer's vertex a tracked ray
// reached leaves through its own surface: its light is the path's where no estimate at the vertex
// where the ray's track starts owns its chain, which the raygen asks once its shadow ray passed
// (`start_ray_check`). The check word, the last of the bent words, holds the job's slope at the
// surface as two halves, the light's id and the surfaces its chain crosses.
public static const uint MANIFOLD_JOB_CHECK = 0xfffffffcu;
// In the light word of a job toward a light, with its id: the light is the sample the pixel's
// reservoir kept (`FirstLight`), which the reservoir drops where the job's ray is blocked.
public static const uint JOB_KEPT_LIGHT = 1u << 31;

// The light word of a directional job that no manifold walk takes, of a path's first vertex that
// draws with its pixel's local sampler, whose tiles count how many such jobs' light arrives.
public static const uint JOB_FIRST_DIRECTIONAL = 0xfffffffbu;

// Whether a view's first vertex on a G-buffer surface may take a directional light by a shadow job
// of its own, beside its other lights' (`LightPick.apart`): on Metal, whose denoiser is MetalFX. It
// averages neighbors on a scale that flattens toward bright light, so in sunlight the pixels that
// drew a lamp or the sky, dark among bright ones, darken the picture along shadow edges. DLSS keeps
// that light.
public bool directional_apart()
{
    __target_switch
    {
    case metal:
        return may(MAY_DIRECTIONAL) && may(MAY_LOCAL);
    default:
        return false;
    }
}

// In the light word of a job toward a light that is no directional one, with its id: a
// JOB_FIRST_DIRECTIONAL job waits in the same words (`PathWords` 2, 4 and 5, below).
public static const uint JOB_BESIDE_DIRECTIONAL = 1u << 30;

// Whether the job of light word `word` shares its words with a directional one.
public bool beside_directional(uint word)
{
    return directional_apart() && word < JOB_FIRST_DIRECTIONAL && (word & JOB_BESIDE_DIRECTIONAL) != 0;
}

// Whether light word `word` of a job is JOB_FIRST_DIRECTIONAL.
public bool first_directional_job(uint word)
{
    return may(MAY_DIRECTIONAL) && may(MAY_LOCAL) && word == JOB_FIRST_DIRECTIONAL;
}

// The light id that light word `word` of a job holds; NO_LIGHT, JOB_FIRST_DIRECTIONAL and
// MANIFOLD_JOB_* as they are.
public uint job_light_id(uint word)
{
    return may(MAY_FIRST_LIGHTS) && word < JOB_FIRST_DIRECTIONAL ? word & ~JOB_KEPT_LIGHT : word;
}
// The walk's start word's last lane where a walking job's gather drew the point its ownership
// takes in the word's first three (`path_gather`), which no walk's state is; the job's vertex
// leaves 0 there.
public static const uint GATHER_POINT = 0xffffffffu;
public static const uint MANIFOLD_CHECK_WORD = MANIFOLD_BENT_WORD + 3;
// The density word of a ray that crossed the surfaces of solid dielectrics by transmission since
// its vertex last scattered, which the manifold words track: PDF_TRACKED less the density the
// last surface's scatter gave the ray, which weighs the lights it meets but the directional ones.
public static const float PDF_TRACKED = -2.0;

// The density a ray's density word `w` gives its direction: a tracked ray's last surface's.
public float ray_density(float w)
{
    return w <= PDF_TRACKED ? PDF_TRACKED - w : w;
}
// What the vertex that left a bent job was, which its re-run takes: a ray's hit, the G-buffer's
// surface, where a subsurface walk leaves, or a point in an interior's medium.
public static const uint BENT_HIT = 0;
public static const uint BENT_FIRST = 1;
public static const uint BENT_EXIT = 2;
public static const uint BENT_MEDIUM = 3;
// The second payload word of a vertex's re-run that weighs its bent job's light, which a hit's
// invoke otherwise leaves 0.
public static const uint PAYLOAD_BENT = 1;
// That word of a hit's vertex that a stage without MAY_GO_ON ran before: it skips the world cache.
public static const uint PAYLOAD_MISSED = 2;
// What a stage without MAY_GO_ON hands back in that word where the path goes on, of which it
// stored nothing.
public static const uint PAYLOAD_GOES_PAST = 1u << 31;

// The callable that weighs the light of an emitter that has a coat or a fuzz by what they pass
// toward a vertex's shadow ray (`emitter_view_layer`), which a pipeline whose emitters may have
// one holds. It evaluates the emitter's surface, which no hit stage holds a second copy of.
public static const uint CALL_EMITTER_VIEW = 5;
// The callables of the caustic photons: the grid's gather, which a raygen calls where a vertex
// leaves one (PAYLOAD_GATHERS), the photon's start, which the photons' raygen calls first, and
// its deposit, which that raygen calls where a vertex leaves one.
public static const uint CALL_GATHER = 10;
public static const uint CALL_PHOTON_START = 11;
public static const uint CALL_DEPOSIT = 12;
// The callable of the gather of the reference's map of caustic photons, which evaluates the
// vertex's BSDF per photon.
public static const uint CALL_MAP_GATHER = 13;
// The callable that weighs a dispersive layer's companion wavelengths toward the hero's draw.
public static const uint CALL_DISPERSE = 14;
// The callables of a manifold walk's steps, which a pipeline whose paths may walk one holds: at a
// surface, which a face ray's hit calls, and at the chain's end, which the raygen calls.
public static const uint CALL_MANIFOLD_FACE = 6;
public static const uint CALL_MANIFOLD_END = 17;
// The callable of the vertex where an interior's real-time walk meets its surface, which the
// surface's layer stage calls with what it resolved there.
public static const uint CALL_WALK_MEETS = 15;
// The callable of the linked environment's exact radiance, which the accumulation reference's
// raygen calls for its misses and environment shadow jobs (`path_sky`): its payload holds the
// direction in xyz and in w a seed; it hands back the radiance.
public static const uint CALL_SKY = 16;

// A caustic photon's hot word 5's last word where surfaces cast no shadow from its light: its ray
// toward the light is not traced.
public static const uint PHOTON_UNSHADOWED = 1;

// `PathHot.flags`.
public static const uint HOT_SHADOW = 1 << 0;       // a shadow job is pending, or two in the same words (JOB_BESIDE_DIRECTIONAL): the raygen traces them before the path's ray
public static const uint HOT_SHADOW_FAR = 1 << 1;   // its target is a direction: the light lies at infinity
public static const uint HOT_RAY = 1 << 2;          // the path has a ray to trace
public static const uint HOT_CAMERA = 1 << 3;       // which is its camera ray: its vertex is the path's first
public static const uint HOT_DIFFUSE = 1 << 4;      // the ray left a diffuse lobe
public static const uint HOT_COUNTED = 1 << 5;      // light its ray meets counts toward the root's mode
public static const uint HOT_MEDIUM = 1 << 6;       // the ray left a point in a medium, which has no normal
// An update path's hit, or a photon's, left its vertex for the raygen to record; on a view path
// under sparse paths, the opaque vertex its ray reaches records the cell the path feeds: every one
// of a block's full path, and of another the first bounce's hit whose cell has yet to settle
// (`sparse_end`).
public static const uint HOT_ARRIVED = 1 << 7;
// The ray's vertex drew its directional lights with no normal, as a point in a medium does, which
// light along the ray is weighed against: an opaque vertex inside an interior, whose estimate takes
// a directional light by the direction its walk bends it to (`any_side_nee`), a thin wall that
// passes light through diffusely, or a strand of hair (`two_sided_nee`).
public static const uint HOT_ANY_SIDE = 1 << 15;
public static const uint HOT_INTERIOR = 1 << 16;    // the path lies in an interior, which its cold words list
// The path lies in an interior, which its cold words list, but its camera ray takes none of the
// medium, whose segment the froxels hold: its first vertex takes the interior on.
public static const uint HOT_INTERIOR_HELD = 1 << 17;
// Ideal windows passed the ray on as it reached them, from the point its cold words keep
// (`cold_from_word()`): its other words weigh it as the vertex before them left it.
public static const uint HOT_WINDOW = 1 << 18;
// Bits of a path ray's first payload word that its cover (`path_payload`) leaves free: traversal's
// any-hits ignore them, and the shader of the hit reads them.
public static const uint PAYLOAD_WEIGHED = 1 << 14; // a walk weighed the ray's stretch in its interior, or a march the linked medium along it: the hit takes none of it
public static const uint PAYLOAD_EXIT = 1 << 15;    // the hit is where a subsurface walk leaves, or on a layer where an interior's real-time walk meets its surface
public static const uint PAYLOAD_WALKED = 1 << 16;  // the path walked
// What a hit's shader hands back in its payload's second word: the vertex drew a subsurface walk,
// which the path's cold words hold (`cold_walk_word`), it resolved the surface where one leaves
// into them (`cold_exit_word`) for the callable of that vertex, or an interior's walk that met its
// surface goes on inside from its cold words.
public static const uint PAYLOAD_WALKS = 1;
public static const uint PAYLOAD_EXITS = 2;
public static const uint PAYLOAD_GOES_ON = 3;
// The bits of those.
public static const uint PAYLOAD_NEXT = 3;
// Beside them, what the vertex left for the raygen: the gather of the caustic photons, in the path's
// words (PATH_CHAIN_WORDS), and from PAYLOAD_SNAPSHOT_SHIFT on, 1 past the snapshot it took where it
// split the path by wavelength, which the raygen fills (`copy_snapshot`), or 0.
public static const uint PAYLOAD_GATHERS = 1 << 2;
public static const uint PAYLOAD_SNAPSHOT_SHIFT = 3;
// What the callable of a vertex in an interior's medium runs, by its payload's second word: a
// scatter's vertex, the walk a scatter starts, and the vertex where a walk stopped at its cap
// leaves the interior.
public static const uint MEDIUM_SCATTERS = 0;
public static const uint MEDIUM_WALKS = 1;
public static const uint MEDIUM_CAPPED = 2;
// In the accumulation reference, outside every interior: the free flight of the path's ray
// through the linked medium over the payload's first word in m, which runs the vertex where it
// scatters (`linked_flight`), and that vertex.
public static const uint MEDIUM_FLIGHT = 3;
public static const uint MEDIUM_LINKED = 4;
// In real time, the walk of a scatter where the interior is dense through its depth there, else the
// scatter's vertex. The callable hands back which in the payload's second word.
public static const uint MEDIUM_WALKS_DEEP = 5;
// With one of those, the vertex's re-run that weighs its bent job's light.
public static const uint MEDIUM_BENT = 1 << 8;
// The density word of a ray whose vertex's next-event estimation took the lights it meets, which
// it meets for nothing: a walk's way out in real time.
public static const float PDF_LIT = -1.0;
// The density word of a ray that went straight on through solid glass past the dielectric depth
// (`Bsdf.straight_on`), whose directional, sphere and rect lights the walks of the estimates before
// it take through that glass (`meets_no_disc`): less a sixteenth for each face the ray has crossed
// since the vertex that scattered it, MANIFOLD_CROSSINGS at most, the reach of a walk.
public static const float PDF_WALKED = -1.5;
public static const float PDF_WALKED_FACE = 1.0 / 16.0;
// The density word of a ray that went straight on through a face for the light the face reflects
// (`stray` of `Bsdf.straight_on`), and has met only ideal surfaces since. That light leaves the
// glass another way, so a small light would show in single pixels where it isn't seen
// (`meets_no_disc`).
public static const float PDF_STRAY = -1.25;

// Whether a ray of density word `w` went straight on through solid glass within a walk's reach.
public bool walked_ray(float w)
{
    return w < PDF_WALKED && w > PDF_TRACKED;
}

// Whether a ray of density word `w` went straight on through solid glass and meets directional,
// sphere and rect lights for nothing. It meets every other light whole.
public bool meets_no_disc(float w)
{
    return walked_ray(w) || w == PDF_STRAY;
}
// The entered word of a path that entered no interior it lies in: not a point.
public static const uint NO_ENTRY = 0xffffffffu;
// From HOT_DEPTH_SHIFT, the vertices the path has scattered at, HOT_DEPTH_MASK at most, below
// HOT_ANY_SIDE.
public static const uint HOT_DEPTH_SHIFT = 8;
[Host] public static const uint HOT_DEPTH_MASK = 0x7f;
// From HOT_DIMENSION_SHIFT, the sampler dimension the path's next draw takes.
public static const uint HOT_DIMENSION_SHIFT = 19;
static const uint HOT_BELOW_DIMENSION = (1u << HOT_DIMENSION_SHIFT) - 1;

// The hot words of a path: `at + k` is its word k. Where the launches of a wavefront each load and
// store some of the words of every path (`UNIFORM_REORDER`), a word lies beside the other paths'
// same word, and elsewhere beside its own path's others.
public struct PathWords
{
    uint4* first;
    uint stride;
}

public uint4* operator+(PathWords at, uint k) { return at.first + k * (UNIFORM_REORDER ? at.stride : 1); }
public uint4 load_coherent(PathWords at) { return load_coherent(at.first); }
public void store_coherent(PathWords at, uint4 v) { store_coherent(at.first, v); }

// A path's hot state as its shaders hold it.
public struct PathHot
{
    float3 origin;           // of its ray
    uint flags;              // HOT_*, its depth and its sampler dimension
    float3 dir;              // of its ray, unit
    float pdf;               // the density its vertex's scatter gave `dir`; 0 for an ideal-specular one
    float3 throughput;
    float run;               // the probability its vertex ran next-event estimation, negated where `ran_local` (`ray_run_word`)
    float2 cone;             // the ray cone's width at the origin and its spread
    float3 normal;           // the shading normal of the vertex the ray left; none with HOT_MEDIUM
    float3 radiance;         // gathered so far
    uint light;              // the pending shadow job's light, for the feedback its light gives
    float3 shadow_origin;
    float3 shadow_target;    // the point on the light its ray ends before, or with HOT_SHADOW_FAR its direction
    float3 shadow_light;     // what the job adds where its ray meets nothing

    uint depth()
    {
        return (flags >> HOT_DEPTH_SHIFT) & HOT_DEPTH_MASK;
    }

    uint dimension()
    {
        return flags >> HOT_DIMENSION_SHIFT;
    }

    [mutating]
    private void set_depth(uint depth)
    {
        flags = (flags & ~(HOT_DEPTH_MASK << HOT_DEPTH_SHIFT)) | (min(depth, HOT_DEPTH_MASK) << HOT_DEPTH_SHIFT);
    }

    [mutating]
    private void set_dimension(uint dimension)
    {
        flags = (flags & HOT_BELOW_DIMENSION) | (dimension << HOT_DIMENSION_SHIFT);
    }
}

// A ray's `run` as its words carry it: `run` itself, negated where its vertex drew its light
// candidates from a mixture with its pixel's local sampler, whose density the light the ray meets
// is weighed by. The words have no other bit free for it.
public float ray_run_word(float run, bool local)
{
    return local ? -run : run;
}

// Whether a ray's vertex drew its light candidates with its pixel's local sampler, from the run its
// words carry.
public bool ran_local(float run)
{
    return (asuint(run) >> 31) != 0;
}

// The hot words of a path, in order:
//   0  origin, flags
//   1  dir as a 2 x 16-bit octahedral code, normal as one, throughput as three halves, infinite past the
//      largest, which ends the path (`carries`), and run as a half
//   2  the cone as two halves, the blue of the shadow job's light, a spare word, the job's light id
//   3  radiance, pdf
//   4  shadow origin, the red of the job's light
//   5  shadow target, the green of the job's light
// Under JOB_BESIDE_DIRECTIONAL the light of word 4's job is RGBE in that word's last lane, and the
// directional job's in word 5's, with its direction as an octahedral code in the blue's lane and in
// the spare word its origin's offset from the other's, as `pack_signed9e5` packs it.
// A direction keeps 16 bits a component: under 4e-5 rad, which no scatter's lobe resolves.
public PathHot load_hot(PathWords at)
{
    uint4 w0 = load_coherent(at);
    uint4 w1 = load_coherent(at + 1);
    uint4 w2 = load_coherent(at + 2);
    PathHot p;
    p.origin = asfloat(w0.xyz);
    p.flags = w0.w;
    p.dir = oct_decode_snorm16(w1.x);
    p.normal = oct_decode_snorm16(w1.y);
    float2 b_run = halves(w1.w);
    p.throughput = float3(halves(w1.z), b_run.x);
    p.run = b_run.y;
    p.cone = halves(w2.x);
    p.shadow_light = float3(0.0);
    p.light = w2.w;
    float4 w3 = asfloat(load_coherent(at + 3));
    p.radiance = w3.xyz;
    p.pdf = w3.w;
    p.shadow_origin = float3(0.0);
    p.shadow_target = float3(0.0);
    return p;
}

// The throughput in a path's hot word 1.
public float3 hot_throughput(uint4 w1)
{
    return float3(halves(w1.z), halves(w1.w).x);
}

// `flags` with the sampler dimension `dimension`.
public uint hot_flags(uint flags, uint dimension)
{
    return (flags & HOT_BELOW_DIMENSION) | (dimension << HOT_DIMENSION_SHIFT);
}

// Stores `p` but its shadow job's ray and the rest of its light, which `store_shadow` stores where
// one is pending.
public void store_hot(PathWords at, PathHot p)
{
    store_coherent(at, uint4(asuint(p.origin), p.flags));
    store_coherent(at + 1, uint4(oct_encode_snorm16(p.dir), oct_encode_snorm16(p.normal), as_halves(p.throughput.xy), as_halves(float2(p.throughput.z, p.run))));
    store_coherent(at + 2, uint4(as_halves(p.cone), asuint(p.shadow_light.z), 0, p.light));
    store_coherent(at + 3, uint4(asuint(p.radiance), asuint(p.pdf)));
}

// Where the scene's paths may gather caustic photons, the light the lights other than the
// environment send through chain vertices (surfaces that chain, met by their lobes that are not
// diffuse) to a vertex's diffuse lobes is the photons': a path's chain word (`PathChain`) says
// what of the light its ray finds past such vertices stays its own. It holds the word as its last
// vertex left it in its first two lanes, and as that vertex found it in the last two, which the
// vertex's re-run for a bent job reads.
public struct PathChain
{
    // The share of its value outside the diffuse lobes of the last vertex that was no chain
    // vertex, or 0 past a chain vertex whose diffuse lobes the path went on by.
    float3 keep;
    // The path's ray crossed a chain vertex since that vertex.
    bool through;

    // What of an owned light the path's ray meets stays the path's.
    float3 owned()
    {
        return through ? keep : float3(1.0);
    }
}

// The words of a path that may gather caustic photons: its chain (`PathChain`), then what its last
// vertex hands their gather (`GatherCall`).
[Host] public static const uint PATH_CHAIN_WORDS = 4;

// The chain of a path whose first vertex is yet to come: every light it finds is its own.
public PathChain new_chain()
{
    PathChain c = { float3(1.0), false };
    return c;
}

// The chain word at `at` as its vertex left it, or `before` it.
public PathChain load_chain(uint4* at, bool before)
{
    uint4 w = load_coherent(at);
    uint2 h = before ? w.zw : w.xy;
    float2 b = halves(h.y);
    PathChain c = { float3(halves(h.x), b.x), b.y != 0.0 };
    return c;
}

// Stores the chain word at `at` of a vertex that found `before` and leaves `after`.
public void store_chain(uint4* at, PathChain after, PathChain before)
{
    store_coherent(at, uint4(as_halves(after.keep.xy), as_halves(float2(after.keep.z, after.through ? 1.0 : 0.0)),
        as_halves(before.keep.xy), as_halves(float2(before.keep.z, before.through ? 1.0 : 0.0))));
}

// Where a path may split by wavelength, its spectral words (`PathSpectral`), apart from its hot
// and cold ones. A path's wavelengths are drawn at the first dispersive layer it meets; before
// that its colors are plain RGB. From there it follows the hero's refraction, and every
// companion's estimate is weighed per channel by its own BSDF and density at each direction the
// hero drew at a dispersive layer, over the mean density of all four (the balance heuristic over
// wavelengths). The words hold per wavelength those BSDF values and densities over the hero's,
// the transfer that takes the path's light to Rec.2020 through them with the sample that draws
// them, the light it gathered before the transfer last changed, already through it, and its
// flags (SPECTRAL_*). The hot words' radiance is what the path gathered since, which goes through
// the transfer it has now.
[Host] public static const uint PATH_SPECTRAL_WORDS = 6;
// The flags' bit set once the path's wavelengths are drawn.
public static const uint SPECTRAL_ON = 1u;
// Only a packet with live companions needs the four words of BSDF values and densities.
public static const uint SPECTRAL_PACKET = 4u;

// The flags' bit set while a real-time view path may still split at its first ideal refraction
// by a dispersive layer, where its companions would leave it: a pixel whose estimate held one
// wavelength there would hand ray reconstruction a fully saturated color, which it does not
// average back. Each live companion then goes on along its own refraction in a launch of its own
// (`CompanionList`), from the hero's state past that vertex (`SNAPSHOT_*`), without the light the
// hero gathered before.
public static const uint SPECTRAL_SPLITS = 2u;

public struct PathSpectral
{
    float sample;
    float3x4 value;          // a row per channel, a column per wavelength
    float4 density;
    float3 transfer;
    float3 committed;
    bool splits;             // SPECTRAL_SPLITS

    // The transfer of the values and densities.
    [mutating]
    void update(Wavelengths w)
    {
        float mean = dot(density, float4(1.0 / float(WAVELENGTHS)));
        transfer = mean > 0.0 ? spectral_transfer(w, value) / mean : float3(0.0);
    }
}

// Leaves the spectral words at `at` undrawn, as a path starts, that `splits` or not
// (SPECTRAL_SPLITS).
public void reset_spectral(uint4* at, bool splits)
{
    store_coherent(at + 5, uint4(0, 0, 0, splits ? SPECTRAL_SPLITS : 0));
}

// Whether the spectral words at `at` hold drawn wavelengths.
bool spectral_on(uint4* at)
{
    return (load_coherent(at + 5).w & SPECTRAL_ON) != 0;
}

public PathSpectral load_spectral(uint4* at)
{
    PathSpectral p;
    p.value = float3x4(asfloat(load_coherent(at)), asfloat(load_coherent(at + 1)), asfloat(load_coherent(at + 2)));
    p.density = asfloat(load_coherent(at + 3));
    float4 t = asfloat(load_coherent(at + 4));
    p.transfer = t.xyz;
    p.sample = t.w;
    uint4 c = load_coherent(at + 5);
    p.committed = asfloat(c.xyz);
    p.splits = (c.w & SPECTRAL_SPLITS) != 0;
    return p;
}

public void store_spectral(uint4* at, PathSpectral p)
{
    for (uint c = 0; c < 3; c++)
        store_coherent(at + c, asuint(p.value[c]));
    store_coherent(at + 3, asuint(p.density));
    store_coherent(at + 4, asuint(float4(p.transfer, p.sample)));
    store_coherent(at + 5, uint4(asuint(p.committed), SPECTRAL_ON | SPECTRAL_PACKET | (p.splits ? SPECTRAL_SPLITS : 0)));
}

// The transfer of one wavelength is final. Subsequent dispersive hits need only its sample.
public void store_alone(uint4* at, float sample, float3 weighted, float density, float3 committed)
{
    float mean = density / float(WAVELENGTHS);
    float3 transfer = mean > 0.0 ? weighted / mean : float3(0.0);
    store_coherent(at + 4, asuint(float4(transfer, sample)));
    store_coherent(at + 5, uint4(asuint(committed), SPECTRAL_ON));
}

// The transfer of the spectral words at `at`: 1 where the path has not drawn its wavelengths.
public float3 load_transfer(uint4* at)
{
    return spectral_on(at) ? asfloat(load_coherent(at + 4)).xyz : float3(1.0);
}

// What a path whose hot words gathered `pending` since its transfer last changed gathered in all.
public float3 spectral_radiance(uint4* at, float3 pending)
{
    uint4 c = load_coherent(at + 5);
    if ((c.w & SPECTRAL_ON) == 0)
        return pending;
    return asfloat(c.xyz) + asfloat(load_coherent(at + 4)).xyz * pending;
}

// A caustic photon's record: its flux in the first three lanes, and its caster cluster's aim cell
// in the last, with PHOTON_SEEN once it deposited in a cell the view read the frame before.
[Host] public static const uint PATH_PHOTON_RECORD_WORDS = 1;
public static const uint PHOTON_SEEN = 1u << 31;

// A view path's record, a word in its slot of the launch's records: the light its feedback names,
// one of those that lit it, kept in proportion to what each added (`view_light`).
[Host] public static const uint PATH_VIEW_RECORD_WORDS = 1;
// An update path's: the key and `CacheCell.carry` of the cell it last added to in its first word's
// first three lanes, 0 (no cell's key) before it adds to one, and in the last whether the vertex that
// a launch of its own ran left a gather; then the vertex its last hit left for the raygen to record,
// three words (`UpdateVertex`), the last of which says what it is where the scene's interiors
// scatter (UPDATE_AT_*).
[Host] public static const uint PATH_UPDATE_RECORD_WORDS = 4;
public static const uint UPDATE_CELL_AT = 0;
public static const uint UPDATE_VERTEX_AT = 1;
// A vertex on an opaque surface; a scatter in an interior's medium, whose last word's other lanes
// then take the light its job's seeded walks found, and whose normal is the interior's material; and
// the light of a cell the path took, at its end or past its dielectric depth, which the weight then
// holds for the raygen to add.
public static const uint UPDATE_AT_SURFACE = 0;
public static const uint UPDATE_AT_SCATTER = 1;
public static const uint UPDATE_AT_END = 2;
// A view's under sparse paths: its first word, then the cell a path that is not its block's full one
// feeds, that of its first bounce's hit.
[Host] public static const uint PATH_SPARSE_VIEW_RECORD_WORDS = 3;
public static const uint SPARSE_FEED_AT = 1;
// A full path's (LIGHT_FULL_PATHS): its first word, then its pixel (`slot_pixel`), and where it takes
// the light of manifold walks for its whole block, what of that light it gathered, with
// FULL_WALKS_ALONE in the last lane once it takes it for itself alone (`add_walked`); and where its
// pipeline may run sparse paths, the cells it feeds, SPARSE_FEED_WORDS for each of its first
// SPARSE_FEEDS opaque vertices. A path that runs again (LIGHT_REPLAYS) keeps the light it runs for in
// the walks' word (`add_replayed`), and the cell it fed the first time in the first of the cells'.
[Host] public static const uint PATH_FULL_RECORD_WORDS = 3;
public static const uint FULL_PIXEL_AT = 1;
public static const uint FULL_WALKS_AT = 2;
public static const uint FULL_WALKS_ALONE = 1;
public static const uint FULL_FEEDS_AT = PATH_FULL_RECORD_WORDS;
// Opaque vertices of a full path that feed the world cache at most, as many as an update path's.
[Host] public static const uint SPARSE_FEEDS = 4;
// The words of a cell a view path feeds from an opaque vertex, as `sparse_feed` reads them: its key,
// the vertex's albedo (`pack_rgb9e5`) and the albedo times the path's throughput there (three half
// floats), the radiance the path had gathered there, SPARSE_FEED_SET where it feeds one, and the
// cell's `CacheCell.carry` from SPARSE_FEED_CARRY_SHIFT. The first vertex on the G-buffer's surface,
// whose stage every path runs, leaves its cell for `sparse_feed` to find (SPARSE_FEED_GBUFFER),
// with its normal there (`cache_normal_encode`) in place of the key.
[Host] public static const uint SPARSE_FEED_WORDS = 2;
public static const uint SPARSE_FEED_SET = 1u << 16;
public static const uint SPARSE_FEED_CARRY_SHIFT = 17;
public static const uint SPARSE_FEED_GBUFFER = 1u << 31;
// The least weight in a channel a feed divides by, as a half: its least normal value. A feed whose
// weight has a channel above 0 but below it is left out, rather than add that channel as 0.
public static const float SPARSE_FEED_FLOOR = 6.104e-5;

// What an update path's hit leaves of its vertex, which the raygen adds to the path's record.
public struct UpdateVertex
{
    float3 position;
    uint normal;             // its cache cells' normal (`cache_normal_encode`)
    float3 weight;           // the albedo as the cache holds light by it, times the path's throughput there
    uint albedo;             // that albedo, as `pack_rgb9e5`
}

// A split hero's snapshot past its split vertex, which its companions start from: its hot words,
// chain word and cold words and the track of its manifold words; the vertex's point and geometric
// normal, with whether its ray leaves along its own line through the point; its wavelength sample
// with the density of all four; and per companion its direction and value.
public static const uint SNAPSHOT_HOT = 0;
public static const uint SNAPSHOT_CHAIN = SNAPSHOT_HOT + PATH_HOT_WORDS;
public static const uint SNAPSHOT_COLD = SNAPSHOT_CHAIN + 1;
public static const uint SNAPSHOT_TRACK = SNAPSHOT_COLD + COLD_MEDIUM_WORDS + INTERIOR_POINT_WORDS;
public static const uint SNAPSHOT_SURFACE = SNAPSHOT_TRACK + MANIFOLD_TRACK_WORDS;
public static const uint SNAPSHOT_NORMAL = SNAPSHOT_SURFACE + 1;
public static const uint SNAPSHOT_SPECTRAL = SNAPSHOT_NORMAL + 1;
public static const uint SNAPSHOT_COMPANIONS = SNAPSHOT_SPECTRAL + 1;
[Host] public static const uint SNAPSHOT_WORDS = SNAPSHOT_COMPANIONS + WAVELENGTHS - 1;
public static const uint NO_SNAPSHOT = ~0u;
