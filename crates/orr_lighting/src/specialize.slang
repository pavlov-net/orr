// What the paths of a pipeline may meet, as specialization constants. A pipeline made with a
// bit clear runs only paths that never meet that feature, so the driver compiles the feature's
// code out of it; the renderer (`view.rs`) sets every bit it cannot rule out for the scene, the
// view and the paths' source. A pipeline made without a value may meet everything.
//
// A test of the form `may(bit) && condition` keeps the condition's result wherever the bit is
// set, and is exact with the bit clear only while the condition is false for every path of the
// pipeline: that is what each bit's line below promises.
//
// Only a kernel that exports `PATH_SPECIALIZES` reads the constant. In every other kernel each
// test is true at link time, so any module may test a bit without putting the constant into the
// interface of kernels that are made without it.
module specialize;

// `PATH_SPECIALIZES`, which a kernel made for a mask exports, and the second word,
// `path_may2`, for what orr_scene's surface and hit code may meet.
__exported import orr_scene.scene_may;
import orr_shaders.abi;

#ifdef ORR_UNSPECIALIZED
// A build whose target has no specialization constants (the CPU tests') holds everything.
static const uint path_may = 0xffffffffu;
#else
[vk::constant_id(110)] const uint path_may = 0xffffffffu;
#endif

// A third word of the same contract, for what the first two have no bits left for.
#ifdef ORR_UNSPECIALIZED
static const uint path_may3 = 0xffffffffu;
#else
[vk::constant_id(115)] const uint path_may3 = 0xffffffffu;
#endif

/// The root may give its pixels' first lights from light reuse (`first_lights` is set).
[Host] public static const uint MAY_FIRST_LIGHTS = 1 << 0;
/// A dispersive layer splits a path by wavelength: dispersion is on and a material may disperse.
[Host] public static const uint MAY_DISPERSION = 1 << 1;
/// `PathRoot.caustics` may be set: surfaces chain, vertices gather the photons' light.
[Host] public static const uint MAY_CAUSTICS = 1 << 2;

// The paths' sources (`PathRoot.source`): a pipeline holds the record of each source it may run.

/// The paths may be a view's.
[Host] public static const uint MAY_VIEW = 1 << 3;
/// The paths may be a view's background layer's.
[Host] public static const uint MAY_BACKGROUND = 1 << 4;
/// The paths may be the world cache's update paths.
[Host] public static const uint MAY_UPDATE = 1 << 5;
/// The paths may be caustic photons.
[Host] public static const uint MAY_PHOTON = 1 << 6;

// What the paths' root may say, each bit clear only where the root says otherwise.

/// The root may ask for a debug view: `PathRoot.mode` is not PATH_FULL, or
/// DIELECTRIC_DEBUG_LAYER is set.
[Host] public static const uint MAY_DEBUG = 1 << 7;
/// The root may ask for the accumulation reference (DIELECTRIC_REFERENCE), whose photons may land
/// in its photon map (CAUSTICS_MAP).
[Host] public static const uint MAY_REFERENCE = 1 << 8;
/// The root may ask for a second pass for the frosted-glass term (DIELECTRIC_FROST).
[Host] public static const uint MAY_FROST = 1 << 9;
/// The root may let an opaque vertex start subsurface walks.
[Host] public static const uint MAY_WALK = 1 << 10;
/// The root may give the view's local light samplers (`local` is set).
[Host] public static const uint MAY_LOCAL = 1 << 11;
/// The root may give the view's froxels (`froxels` is set).
[Host] public static const uint MAY_FROXELS = 1 << 12;
/// The root may let paths end in the world cache (CACHE_TERMINATE).
[Host] public static const uint MAY_CACHE = 1 << 13;

// The lobes of the surfaces the pipeline shades: a bit clear leaves its lobe out of the BSDF.

/// A surface may have a coat weight above 0.
[Host] public static const uint MAY_COAT = 1 << 14;
/// A surface may have a fuzz weight above 0.
[Host] public static const uint MAY_FUZZ = 1 << 15;
/// A surface may have a thin film weight above 0.
[Host] public static const uint MAY_FILM = 1 << 16;
/// A surface may have a subsurface weight above 0.
[Host] public static const uint MAY_SUBSURFACE = 1 << 17;
/// Every lobe bit: `MAY_COAT`, `MAY_FUZZ`, `MAY_FILM` and `MAY_SUBSURFACE`.
[Host] static const uint MAY_LOBES = MAY_COAT | MAY_FUZZ | MAY_FILM | MAY_SUBSURFACE;

/// A path may lie in an interior: a material bounds one, or the view names the eye's.
[Host] public static const uint MAY_INTERIORS = 1 << 18;
/// A ray may meet a dielectric or a presence layer: geometry of those classes.
[Host] public static const uint MAY_LAYERS = 1 << 19;
/// A ray may meet a triangle that is not opaque in traversal, particles apart, so its candidate
/// handler runs.
[Host] public static const uint MAY_COVERAGE = 1 << 20;
/// The light set may hold a particle entry.
[Host] public static const uint MAY_PARTICLES = 1 << 21;
/// The light set may hold a sphere or rect light.
[Host] public static const uint MAY_LOCAL_LIGHTS = 1 << 22;
/// The light set may hold a directional light.
[Host] public static const uint MAY_DIRECTIONAL = 1 << 23;
/// A surface may emit.
[Host] public static const uint MAY_EMISSIVE = 1 << 24;
/// A surface's specular lobe or coat may be anisotropic (`SceneFeatures::ANISOTROPY`).
[Host] public static const uint MAY_ANISOTROPY = 1 << 25;
/// The surface a stage of a ray tracing pipeline shades may emit: a hit shader made for materials
/// that can, and the first vertex's wherever a surface of the scene can.
[Host] public static const uint MAY_EMITTER = 1 << 26;
/// The medium of an interior may scatter (`SceneFeatures::SCATTERING_INTERIORS`).
[Host] public static const uint MAY_SCATTERING = 1 << 27;
/// The kernels link a medium, whose in-scatter a path's ray outside every interior may march.
[Host] public static const uint MAY_MEDIUM = 1 << 28;
/// A hit's vertex may go on past the world cache. Clear in the hit stages that end the paths that
/// don't and leave the others as they were, which only the launches that end a view's bounces run
/// (`end_bounces`).
[Host] public static const uint MAY_GO_ON = 1 << 29;
/// The scene may hold a medium proxy.
[Host] public static const uint MAY_PROXIES = 1u << 30;
/// The scene may hold a smoke entry.
[Host] public static const uint MAY_SMOKE = 1u << 31;

/// The scene's medium may hold a layer that view rays march (`IMedium.layer`).
[Host] public static const uint MAY3_MEDIUM_LAYER = 1 << 0;

/// Paths that may meet one of these run their first vertex in the launch that takes them on from
/// there.
[Host] public static const uint MAY_WHOLE = MAY_WALK | MAY_DEBUG | MAY_REFERENCE;

// A path may scatter in a medium: an interior's, or the linked medium, which the accumulation
// reference's paths fly through.
public bool may_scatter()
{
    return may(MAY_SCATTERING) || (may(MAY_REFERENCE) && may(MAY_MEDIUM));
}

// Whether any of `bits` may be met.
public bool may_any(uint bits)
{
    return !PATH_SPECIALIZES || (path_may & bits) != 0;
}

public bool may(uint bit)
{
    return !PATH_SPECIALIZES || (path_may & bit) != 0;
}

public bool may3(uint bit)
{
    return !PATH_SPECIALIZES || (path_may3 & bit) != 0;
}
