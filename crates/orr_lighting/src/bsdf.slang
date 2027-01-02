// The real-time OpenPBR 1.1.2 BSDF.
//
// `bsdf_prepare` takes a shading point's `BsdfParams`, its shading and geometric normals and the
// direction toward the viewer, and returns a `Bsdf` that evaluates, samples and gives densities for
// light directions. Directions are unit vectors pointing away from the surface. Values are
// BSDF times the cosine of the light direction; densities are per unit solid angle, and for
// an ideal-specular (delta) lobe `BsdfSample.pdf` is the discrete probability of the lobe.
//
// The model follows adobe/openpbr-bsdf, the reference: EON diffuse, anisotropic GGX with F82
// metal and the specular weight applied as a change of IOR, rough transmission, thin-walled
// diffuse and specular transmission, thin-film iridescence, a coat with darkening and fuzz
// from the Zeltner sheen LTC, each layer scaling the ones below by its albedo complement seen
// from the view, and energy compensation from adobe's tables. Kernels that import this module
// read the tables from the heap slots `orr_lighting.openpbr` names (specialization constant 104);
// defining `ORR_OPENPBR_ARRAY_LUTS` compiles them in instead (CPU builds).
//
// Differences from the reference: reflection-only GGX lobes sample bounded visible normals (Eto and Tokuyoshi 2023); a
// roughness below 0.01 is an ideal mirror and refraction; subsurface transmission is its own
// lobe (`LOBE_VOLUME`), which `Bsdf.subsurface_entry` samples alone for a random walk; lobes
// are chosen by their estimated albedo, glossy ones favored by up to `SPECULAR_BIAS`; no
// dispersion; refraction scales radiance, unless `bsdf_prepare` is told the path is adjoint,
// which is the reference's form; a thin film's reflectance is integrated over each channel's
// color matching function as OpenPBR recommends (`orr_lighting.film`), where the reference
// evaluates it at one wavelength per channel, whose colors swing too far once the film is a few
// hundred nanometers thick; under a thin film the diffuse lobes take the complement of
// the film's specular albedo at the view, not the plain dielectric's from the tables, because
// OpenPBR's white furnace holds with a film and the reference's does not (`openpbr_ref::film`);
// the diffuse lobes take that complement at the view alone, OpenPBR's non-reciprocal albedo
// scaling as Cycles, Karma and MaterialX's graph use it, where the reference's form also takes
// it toward the light over its average, so it weighs light near the normal more and grazing
// light less (`openpbr_ref::spec`); a coat widens the base's roughness by OpenPBR's coat "Roughening", twice the coat's r^4 from
// either side, where the reference adds a share by the coat's IOR and only seen from outside
// (`openpbr_ref::spec`); a random walk's single-scattering albedo comes from a table fitted so a
// thick slab seen head-on through the material's own surface returns the subsurface color, as
// OpenPBR defines that color (`orr_lighting.subsurface`), where the reference uses van de Hulst's
// mapping, which returns the color under light from every direction, ignoring the surface, and
// falls short of it seen head-on; a rough metal scatters as Heitz et al.'s random walk, the spec's
// accurate model: once with the height-correlated Smith term, where the reference's separable one
// loses too much at grazing angles, and more than once with the walk's Fresnel factor and partly
// near the mirror direction, where the reference's cosine lobe takes the average Fresnel squared,
// as if the light met exactly two microfacets, and the specular weight once (`openpbr_ref::spec`,
// `METAL_*`). That light follows the metal's anisotropy as the walk's does, in its energy and its
// shape, where the reference keeps the isotropic metal's (`metal_energy_complement`,
// `metal_streak`; not reciprocal), while a transmissive dielectric's follows it in its loss alone
// (`dielectric_loss_alpha`);
// a clear thin wall keeps all its light at any roughness and under a coat, where the reference
// returns a solid's multiple scattering and takes the coat's IOR into the reflectance alone
// (`openpbr_ref::spec`);
// an opaque dielectric's reflection lobe is scaled, by the view alone, to what that walk returns
// after any number of microfacets, where the reference passes all that its single scattering loses
// on to the diffuse base (`openpbr_ref::layering`, `opaque_dielectric_ms`), and that base, like all
// that lies under a coat, takes the complement of an anisotropic interface's own albedo, where the
// reference takes an isotropic one's, because OpenPBR's white furnace holds at any anisotropy
// (`opaque_dielectric_energy_complement`);
// a solid interface that light passes splits its multiple scattering between its sides as that walk
// does (`dielectric_ms_reflected`) and reflects the view's Fresnel share of its part in the shape of
// its single scattering, where the reference splits it by a table that passes the square of the IOR
// too much out of a solid, as if refraction kept solid angles, and spreads all of it wide;
// coat darkening takes the spec's K and E_b (the view's Fresnel, the hemispherical Fresnel
// albedo, the unwidened specular roughness and normal-incidence albedos), where the reference
// uses average Fresnel factors throughout and the widened roughness (`openpbr_ref::spec`); and
// emission passes the coat and fuzz without the coat's darkening, which OpenPBR gives the base's
// reflection alone, where the reference darkens it too (`openpbr_ref::spec`).
//
// The lobes that reflect specularly shade about `reflection_normal`, which keeps the view's mirror
// direction above the geometric surface; the diffuse lobes keep the shading normal.
//
// `bsdf_prepare` is `bsdf_prepare_layers` followed by `Bsdf.finish` with the fitted `FOLD_*` and
// `METAL_*` constants. `finish`, `eval` and `pdf` are forward-differentiable in `finish`'s `BsdfFit`;
// the functions marked `[TreatAsDifferentiable]` do not depend on it.
module bsdf;

import orr_shaders.math;
import orr_shaders.sampling;
import orr_lighting.film;
import orr_lighting.openpbr;
import orr_lighting.specialize;
import orr_lighting.spectrum;
import orr_scene.scene_may;
// `BsdfParams` and its flags.
__exported import orr_scene.gbuffer;

// `BsdfSample.lobe` flags (adobe's `OpenPBR_BsdfLobeType` values).
// The lobes the BSDFs of a kernel's materials may have beside the base's diffuse and specular
// reflection. A kernel that shades one class of material exports the class's set as
// `BSDF_CLASS`, and the code of every other lobe stays out of it; a kernel that exports none
// shades every material.
public static const uint CLASS_COAT = 1 << 0;
public static const uint CLASS_FUZZ = 1 << 1;
public static const uint CLASS_FILM = 1 << 2;
// Light through the surface: specular transmission and its refraction, a subsurface walk's entry,
// and from inside.
public static const uint CLASS_TRANSMISSION = 1 << 3;
// A thin wall's diffuse and specular transmission.
public static const uint CLASS_THIN = 1 << 4;
public static const uint CLASS_SUBSURFACE = 1 << 5;
// A strand of hair's, `HairBsdf`'s. A path stage of this class shades nothing else.
public static const uint CLASS_HAIR = 1 << 6;
static const uint CLASS_EVERY = 0x7f;
public extern static const uint BSDF_CLASS = CLASS_EVERY;

// Whether the kernel's materials may have lobe set `lobes` (CLASS_*).
public bool class_has(uint lobes)
{
    return (BSDF_CLASS & lobes) != 0;
}

public static const uint LOBE_REFLECTION = 1 << 0;
public static const uint LOBE_TRANSMISSION = 1 << 1;
public static const uint LOBE_DIFFUSE = 1 << 2;
public static const uint LOBE_GLOSSY = 1 << 3;
// An ideal-specular (delta) direction.
public static const uint LOBE_SPECULAR = 1 << 4;
// Transmission into a subsurface medium.
public static const uint LOBE_VOLUME = 1 << 5;

// GGX roughness below which the specular, coat and thin-walled transmission lobes are delta.
public static const float MIRROR_ROUGHNESS = 0.01;
// The largest factor by which lobe selection favors a smooth glossy lobe over its albedo
// share; it falls to 1 at roughness 1.
static const float SPECULAR_BIAS = 2.0;
// The visible normals over which `bsdf_prepare` integrates how much a thin film changes the
// specular albedo. Fewer miss the film's swings with angle and leave the white furnace further
// off.
static const uint FILM_POINTS = 16;

// `bsdf_collapse` moves the coat's and fuzz's albedo onto the base: a share goes on the
// specular lobe's shape and the rest on a cosine lobe. The coat's share is `FOLD_COAT` plus
// `FOLD_COAT_SLOPE` times the coat roughness, the fuzz's `FOLD_FUZZ`, each at most 1. Fitted
// to the eval of the reference changed to follow the spec (`openpbr_ref::spec`) over the harness
// grid (`bsdf-fit` in tests/lighting_math).
public static const float FOLD_COAT = 0.5336713;
public static const float FOLD_COAT_SLOPE = 2.46906;
public static const float FOLD_FUZZ = 0.5684015;

// A metal's multiple scattering. Light that has met one microfacet and not left meets another,
// and leaves after each later hit with chance q, so it keeps F_v F_l q / (1 - F_m (1 - q)) of
// its energy (Kulla and Conty's series), where F_v and F_l are the Fresnel of the facets it
// meets first and last and F_m their mean, for the others. F_v is the metal's Schlick Fresnel at
// cosine METAL_COS r + METAL_COS_VIEW cos_v, with the F82 tint's term at its cosine-weighted
// average, and F_l likewise. 1 - q = METAL_ESCAPE alpha G1(v) G1(l): rougher facets keep the light
// longer, and light at a slant meets only their tops. The form is reciprocal. The constants are
// fitted to the reference changed to follow the spec, whose metal is the random walk's
// (`fit_to_spec` in tests/lighting_math).
public static const float METAL_COS = 0.31995493;
public static const float METAL_COS_VIEW = 0.3237681;
public static const float METAL_ESCAPE = 0.5438168;
// Where that light goes, fitted there to white metals. Light at a slant to smooth facets mostly
// stays near the mirror direction: x min(s_v, s_l) scales the single scattering's own shape, where
// x = METAL_NEAR (1 - alpha) and s is the sine of a direction times the complement ec it scatters
// again. The rest of ec goes on the reference's cosine lobe. Both parts are reciprocal. An
// anisotropic metal keeps some of that rest in its highlight's streak instead (`metal_streak`).
public static const float METAL_NEAR = 0.7938323;
// That complement. The walk's single scattering has the height-correlated Smith term, which loses
// less at grazing angles than the separable one of adobe's tables: G1 / (G1 + k (1 - G1)) of what
// they hold, k = (METAL_SHADOW + METAL_SHADOW_ROUGH r) (1 - METAL_SHADOW_MASKED G1), and
// 1 + METAL_AVERAGE alpha of their average. The part near the mirror direction holds about x s K of
// the light the single scattering reflects, K = 1 - METAL_NEAR_LOST sqrt(r) G1 sin^2, as s_l is
// often the smaller. These follow integrals over the visible
// normals, leaning to losing light, so that a white metal gains next to none.
static const float METAL_SHADOW = 0.85;
static const float METAL_SHADOW_ROUGH = -0.66;
static const float METAL_SHADOW_MASKED = 0.24;
static const float METAL_AVERAGE = -0.047;
static const float METAL_NEAR_LOST = 0.53;

// The coefficients `Bsdf.finish` takes, the `FOLD_*` and fitted `METAL_*` constants in
// `bsdf_prepare`.
public struct BsdfFit : IDifferentiable
{
    float fold_coat;
    float fold_coat_slope;
    float fold_fuzz;
    float metal_cos;
    float metal_cos_view;
    float metal_escape;
    float metal_near;
}

// The fitted constants.
BsdfFit fit_constants()
{
    return { FOLD_COAT, FOLD_COAT_SLOPE, FOLD_FUZZ, METAL_COS, METAL_COS_VIEW, METAL_ESCAPE,
        METAL_NEAR };
}

// A metal's multiple scattering at roughness r and `alpha` (r^2): its Fresnel factor, and where it
// goes.
public struct MetalMultiple : IDifferentiable
{
    // Only what the rest follows from: the fit is constant in a kernel, so a prepared BSDF keeps two
    // values in registers.
    BsdfFit fit;
    no_diff float alpha;
    no_diff float rough;
    no_diff float weight;       // the metal's specular weight, which scales each Fresnel factor

    [ForwardDifferentiable]
    static MetalMultiple make(BsdfFit fit, no_diff float alpha, no_diff float weight)
    {
        return { fit, alpha, no_diff sqrt(alpha), weight };
    }

    // What the height-correlated term leaves of the tables' energy complement `ec` toward a
    // direction of Smith masking `g1`.
    [TreatAsDifferentiable]
    float complement(float ec, float g1)
    {
        float shadow = METAL_SHADOW + METAL_SHADOW_ROUGH * rough;
        return ec * g1 / (g1 + shadow * (1.0 - METAL_SHADOW_MASKED * g1) * (1.0 - g1));
    }

    // s, from the complement toward squared cosine `cos2`.
    [TreatAsDifferentiable]
    static float slant(float complement, float cos2)
    {
        return sqrt(max(1.0 - cos2, 0.0)) * complement;
    }

    // x.
    [ForwardDifferentiable]
    private float near()
    {
        return fit.metal_near * (1.0 - alpha);
    }

    // What scales the single scattering's shape, from s_v and s_l.
    [ForwardDifferentiable]
    float near_part(no_diff float slant_v, no_diff float slant_l)
    {
        return near() * no_diff min(slant_v, slant_l);
    }

    // The part of the complement that does not stay near the mirror direction.
    [ForwardDifferentiable]
    float wide_part(no_diff float complement, no_diff float cos2, no_diff float g1)
    {
        float held = no_diff slant(complement, cos2) * (1.0 - complement) * (1.0 - METAL_NEAR_LOST * sqrt(rough) * g1 * (1.0 - cos2));
        return complement - near() * held;
    }

    // The cosine-weighted average of `wide_part`, from the tables' average complement.
    [ForwardDifferentiable]
    float wide_average(no_diff float table_average)
    {
        return wide_part(table_average * (1.0 + METAL_AVERAGE * alpha), 0.5, 1.0);
    }

    // F_v or F_l toward cosine `c`, for the metal's F82-tint Fresnel of `f0` and `f82`: adobe's
    // `openpbr_metal_schlick_with_f82_tint` with the tint's term as in its average.
    [ForwardDifferentiable]
    float3 fresnel(no_diff float3 f0, no_diff float3 f82, no_diff float c)
    {
        float3 b = no_diff openpbr_compute_metal_schlick_b_factor(f0, f82);
        float m = 1.0 - saturate(fit.metal_cos * rough + fit.metal_cos_view * c);
        float m2 = m * m;
        return saturate(f0 + (1.0 - f0) * m2 * m2 * m - b / 126.0);
    }

    // The factor from F_v and F_l, and the directions' Smith masking, less the first hit's specular
    // weight, which the metal's presence holds.
    [ForwardDifferentiable]
    float3 between(float3 fresnel_v, float3 fresnel_l, no_diff float g1v, no_diff float g1l)
    {
        float held = fit.metal_escape * alpha * g1v * g1l;
        return weight * fresnel_v * fresnel_l * (1.0 - held) / (1.0 - 0.5 * weight * (fresnel_v + fresnel_l) * held);
    }
}

// A direction a BSDF drew, before its value (`Bsdf.draw`).
public struct BsdfDraw
{
    bool drawn;                 // a direction was drawn
    bool delta;                 // of a delta lobe, which no evaluation gives a value
    float3 wi;                  // world space, unit
    float3 l;                   // in the BSDF's frame
    uint lobe;                  // LOBE_*
    uint component;
    float3 weight;              // a delta direction's coefficient
    float delta_pdf;            // and its probability including the choice of lobe
    float spread;               // rad: what the draw spreads a path's ray cone by (`BsdfSample.spread`)
}

public struct BsdfSample
{
    float3 wi;
    float3 weight;               // BSDF x cos / pdf, over every lobe
    float3 diffuse;              // what of `weight` the diffuse lobes give, as `Bsdf.eval`'s `diffuse`
    float pdf;                   // 0: no sample
    uint lobe;                   // LOBE_*
    uint component;              // the lobe drawn, for `Bsdf.delta_value`
    // rad: what the scatter spreads a path's ray cone by: nothing along a delta lobe, 1 along one
    // that draws over the hemisphere (diffuse, multiple scattering, the walk's uniform share), the
    // fuzz's lateral scale of its cosine lobe, else twice the GGX alpha drawn with, of an
    // anisotropic lobe its wider axis's.
    float spread;
}

// Directional albedo from the view, by kind, for guides and lobe selection.
public struct LobeAlbedo : IDifferentiable
{
    float3 diffuse;              // diffuse reflection and thin-walled diffuse transmission
    float3 specular;             // glossy and mirror reflection: specular, coat, fuzz
    float3 transmission;         // glossy and ideal refraction, thin-walled specular transmission
    float3 subsurface;           // into the subsurface medium
}

// What weighs a vertex's light candidates.
public interface ILightDensity
{
    bool specular_only();
    // Whether the vertex's light pick leaves the environment out.
    bool no_environment()
    {
        return false;
    }
    // Whether it takes sphere, point and rect lights alone.
    bool lamps_alone()
    {
        return false;
    }
    float density(float3 wi);
}

// What evaluates the light a vertex picked and the direction its scatter drew too: a surface's
// BSDF, or the phase function of a point in a medium.
public interface IVertexScatter : ILightDensity
{
    float3 eval_and_pdf(float3 wi, out float pdf, out float3 diffuse);
}

// The BSDF of a surface at one point for one view, as a path's vertex takes it: `Bsdf` or
// `orr_lighting.hair`'s `HairBsdf`, whose stages each hold the one their surfaces have.
public interface IBsdf : IVertexScatter
{
    // Directional albedo from the view, by kind.
    LobeAlbedo albedo();
    // About the albedo over all directions of a surface of parameters `p`, its subsurface share
    // taken as diffuse reflection of its color: what the world cache's light, which every surface
    // of a cell shares, scales by there. It must not depend on the view: paths look at a cell's
    // surfaces from other sides than those that fill it, and at a flat angle much of a surface's
    // albedo is a specular lobe that holds little of its light. Hair's follows its view.
    float3 mean_albedo(BsdfParams p);
    // Directional albedo from the view of what `eval_and_pdf`'s `diffuse` holds, on the view's
    // side and on the other.
    float3 diffuse_reflection();
    float3 diffuse_transmission();
    // What the surface's layers pass of its emission toward the view.
    float3 emission_layer();
    // The unit normal the surface's base shades about, toward the view.
    float3 facing();
    // The share of `draw`'s directions that come from lobes narrower than `spread`, which a
    // cache of light by albedo does not stand in for.
    float narrow_share(float spread);
    // The direction the BSDF draws from three uniform numbers in [0, 1), and the sample of it
    // from what `eval_and_pdf` gave there, unless it is `delta`.
    BsdfDraw draw(float3 u);
    BsdfSample drawn_sample(BsdfDraw d, float3 f, float pdf, float3 diffuse);
}

public struct SubsurfaceVolume
{
    float3 extinction;           // 1/m
    float3 albedo;               // single-scattering
    float anisotropy;
}

static const uint COAT = 0;
static const uint FUZZ = 1;
static const uint SPECULAR = 2;
static const uint WALK = 3;
static const uint DIELECTRIC_MS = 4;
static const uint METAL_MS = 5;
static const uint DIFFUSE = 6;
static const uint THIN_SPECULAR = 7;
static const uint THIN_DIFFUSE = 8;
static const uint LOBES = 9;

// Whether `s` drew the base's ideal refraction, which bends each wavelength its own way
// (`Bsdf.refraction`); a thin wall's passes them all straight on.
public bool ideal_refraction(BsdfSample s)
{
    return (s.lobe & (LOBE_SPECULAR | LOBE_TRANSMISSION)) == (LOBE_SPECULAR | LOBE_TRANSMISSION) && s.component == SPECULAR;
}

static const float MIRROR_ALPHA = MIRROR_ROUGHNESS * MIRROR_ROUGHNESS;
// The angular radius of the sun's disc.
static const float SUN_RADIUS = 0.00465;
// adobe's floors: the microfacet alpha, and the alpha below which no energy is visibly lost.
static const float MIN_ALPHA = 1e-6;
static const float MIN_MS_ALPHA = 0.04 * 0.04;
// The smallest view cosine; flatter views lean up to it.
static const float MIN_COS = 1e-4;
// How high over the geometric surface, as a cosine, `reflection_normal` keeps the mirror direction.
static const float MIRROR_CLEARANCE = 0.01;
// The cosine of the smallest tilt `reflection_normal` acts on, 0.0173 rad: `oct_encode_snorm8`, in
// which the G-buffer keeps the geometric normal, is off by up to 0.0167.
static const float LEVEL_COS = 0.99985;
// The IOR the specular weight's limit on F0 leaves of an IOR of 0, which layers above divide by.
static const float MIN_IOR = 2.5e-5;
static const float LARGEST_BELOW_ONE = 0.99999994;

// What `bsdf_prepare_layers` leaves for `Bsdf.finish`: directional albedo estimates per lobe
// without the coat and fuzz folded, and the lobe-selection inputs.
public struct BsdfLayers
{
    bool collapsed;
    float e_ss;                         // the specular lobe's single-scattering albedo
    float coat_roughness;
    float3 e[LOBES];
    LobeAlbedo estimate;                // specular left out
    float3 specular_single;             // the specular lobe's reflection coefficient under the layers
    float3 specular_multiple;           // the dielectric multiple-scattering lobe's reflection
    float3 metal_single;                // the metal's part of `specular_single`
    float3 metal_below;                 // the metal's presence and weight under the layers
    float metal_weight;                 // its specular weight
    float glossy_bias;
    float coat_bias;
    bool dms_floor;
    bool mms_floor;
    float mms_ec;                       // the metal's energy complement toward the view
    float mms_average;                  // and on average
}

// Prepared at one shading point for one view.
public struct Bsdf : IDifferentiable, IBsdf
{
    no_diff float3 t;
    no_diff float3 n;                   // `reflection_normal`, toward the view
    no_diff float3 body;                // the shading normal in (t, b, n), which the diffuse lobes shade about
    no_diff float3 v;                   // the view in (t, b, n)
    no_diff bool inside;
    no_diff float3 layer;               // what the coat and fuzz pass of the view to the base, with the coat's darkening

    no_diff float2 alpha;
    no_diff float alpha_iso;
    no_diff bool mirror;
    no_diff bool bounded;               // reflection only: bounded visible-normal sampling
    no_diff float eta_refraction;
    no_diff float radiance_scale;       // of refraction: 1 / eta_refraction^2, 1 for an adjoint path or a thin wall
    no_diff float eta_transparent;
    no_diff float eta_opaque;
    no_diff float3 reflect_transparent;
    no_diff float3 reflect_opaque;
    no_diff float3 reflect_const;       // on the reflection lobe at any angle: a sheet's whole reflectance, a solid's multiple scattering there
    no_diff float metal;
    no_diff float3 f0;
    no_diff float3 f82;
    no_diff float film;
    no_diff float film_thickness;
    no_diff float film_exterior;
    no_diff float film_ior;
    no_diff float film_interior;
    no_diff float3 transmit;
    no_diff bool sheet;                 // a thin wall that passes light, whose lobes are a window's
    no_diff float glass;                // the share of the surface that is glass, through which `straight_on` goes
    no_diff float3 walk;
    no_diff float walk_ms_share;
    // Where a path walks the walk lobe: its light comes only by the walks that `sample`'s
    // `LOBE_VOLUME` draws start, so `eval`, `pdf` and `density` leave it out.
    no_diff bool walk_apart;
    float3 fold;                        // collapsed coat and fuzz albedo on the specular shape, over its single-scattering albedo
    float3 fold_diffuse;                // collapsed coat and fuzz albedo on a cosine lobe

    no_diff float3 dms_reflect;
    no_diff float3 dms_transmit;
    no_diff float dms_ratio;
    no_diff float dms_ec;
    MetalMultiple metal_multiple;
    float3 metal_view_fresnel;          // F_v of `MetalMultiple`
    float metal_view_wide;              // `wide_part` at the view over its average, without `metal_streak`'s share
    // An anisotropic metal's grooves turn light little along themselves, so light between its
    // microfacets stays in the highlight's streak: as much of `wide_part` as the anisotropy scales
    // the single scattering's own shape instead, by this (Turquin's compensation, 2019).
    float metal_streak;
    no_diff float metal_view_slant;
    // Average energy complements of the dielectric multiple-scattering lobe, 1 where no evaluation
    // needs them, and the view's Smith term: none depends on the light direction.
    no_diff float dms_average_above;
    no_diff float dms_average_below;
    no_diff float g1v;

    no_diff float3 diffuse;
    no_diff float3 thin_diffuse;
    no_diff float diffuse_roughness;
    no_diff float3 diffuse_comp;
    no_diff float3 thin_specular;

    no_diff float coat_presence;        // of the coat lobe, under the fuzz
    no_diff float3 coat_tint;
    no_diff float coat_tint_presence;
    no_diff float coat_eta;
    no_diff float2 coat_alpha;
    no_diff bool coat_mirror;
    no_diff bool own_frames;            // the coat and fuzz do not shade in (t, b, n)
    no_diff float3x3 coat_basis;        // rows: its axes in (t, b, n)
    no_diff float3 coat_v;              // the view in the coat's frame
    no_diff float3x3 fuzz_basis;
    no_diff float3 fuzz_v;

    no_diff float fuzz_presence;
    no_diff float3 fuzz_tint;
    no_diff float3 fuzz_ltc;            // a_inv, b_inv, albedo at the view

    no_diff float3 emitted_layer;       // what the coat and fuzz pass of the base's emission to the view, without the coat's darkening
    float probability[LOBES];
    LobeAlbedo estimate;
    no_diff float3 thin_diffuse_albedo;  // the thin-walled diffuse transmission's share of `estimate.diffuse`

    // Completes `bsdf_prepare_layers` with `fit`: folds the coat and fuzz when collapsed, and
    // sets the albedo estimates and lobe probabilities.
    [mutating, ForwardDifferentiable]
    void finish(no_diff BsdfLayers layers, BsdfFit fit)
    {
        float3 e[LOBES] = layers.e;
        LobeAlbedo a = layers.estimate;
        metal_multiple = MetalMultiple.make(fit, alpha_iso, layers.metal_weight);
        metal_view_fresnel = float3(0.0);
        metal_view_wide = 0.0;
        metal_streak = 0.0;
        metal_view_slant = 0.0;
        float3 metal_regained = float3(0.0);
        if (layers.mms_floor)
        {
            metal_view_fresnel = metal_multiple.fresnel(f0, f82, v.z);
            float complement = no_diff metal_multiple.complement(layers.mms_ec, g1v);
            float wide = metal_multiple.wide_part(complement, no_diff sq(v.z), g1v);
            // The share that goes on the cosine lobe, all of it for an isotropic metal.
            // GPUs may round the quotient of equal alphas past 1.
            float ratio = may(MAY_ANISOTROPY) ? min(alpha.y / alpha.x, 1.0) : 1.0;
            metal_view_wide = ratio * wide / metal_multiple.wide_average(layers.mms_average);
            if (may(MAY_ANISOTROPY))
                metal_streak = (1.0 - ratio) * wide / (1.0 - complement);
            metal_view_slant = no_diff MetalMultiple.slant(complement, sq(v.z));
            // The multiple scattering's albedo, the factor taken as if the light left at the view's
            // own cosine.
            float3 multiple = layers.metal_below * complement
                * metal_multiple.between(metal_view_fresnel, metal_view_fresnel, g1v, g1v);
            e[METAL_MS] = ratio * multiple;
            metal_regained = layers.metal_single * (layers.mms_ec - complement);
            if (may(MAY_ANISOTROPY))
                metal_regained += (1.0 - ratio) * multiple;
            e[SPECULAR] += metal_regained;
        }
        fold = float3(0.0);
        fold_diffuse = float3(0.0);
        if (layers.collapsed)
        {
            float3 glossy = e[COAT] * saturate(fit.fold_coat + fit.fold_coat_slope * layers.coat_roughness)
                + e[FUZZ] * saturate(fit.fold_fuzz);
            fold = glossy / max(layers.e_ss, 0.05);
            fold_diffuse = e[COAT] + e[FUZZ] - glossy;
            e[SPECULAR] += fold * layers.e_ss;
            e[DIFFUSE] += fold_diffuse;
            e[COAT] = float3(0.0);
            e[FUZZ] = float3(0.0);
        }
        a.specular = e[COAT] + e[FUZZ] + fold_diffuse + (layers.specular_single + fold) * layers.e_ss
            + metal_regained + layers.specular_multiple + e[METAL_MS];
        // Table interpolation can leave a complement a rounding error below zero.
        estimate.diffuse = max(a.diffuse, 0.0);
        thin_diffuse_albedo = max(layers.e[THIN_DIFFUSE], 0.0);
        estimate.specular = max(a.specular, 0.0);
        estimate.transmission = max(a.transmission, 0.0);
        estimate.subsurface = max(a.subsurface, 0.0);

        float sum = 0.0;
        [ForceUnroll]
        for (uint i = 0; i < LOBES; i++)
        {
            float w = max(max_component(e[i]), 0.0);
            if (i == SPECULAR || i == THIN_SPECULAR)
                w *= layers.glossy_bias;
            if (i == COAT)
                w *= layers.coat_bias;
            // A lobe no surface here has keeps a constant, which no later product hides.
            probability[i] = lobe_may(i) ? w : 0.0;
            sum += probability[i];
        }
        // The multiple-scattering lobes keep a share where their estimate rounds to nothing.
        if (light_passes() && layers.dms_floor)
            probability[DIELECTRIC_MS] = max(probability[DIELECTRIC_MS], 1e-3 * sum);
        if (layers.mms_floor)
            probability[METAL_MS] = max(probability[METAL_MS], 1e-3 * sum);
        sum = 0.0;
        [ForceUnroll]
        for (uint i = 0; i < LOBES; i++)
            sum += probability[i];
        // A normal sum keeps the reciprocal finite; below it the lobes are black anyway.
        float inv_sum = sum >= F32_MIN_NORMAL ? 1.0 / sum : 0.0;
        [ForceUnroll]
        for (uint i = 0; i < LOBES; i++)
            probability[i] = lobe_may(i) ? probability[i] * inv_sum : 0.0;
    }

    // Directional albedo from the view, by kind.
    LobeAlbedo albedo()
    {
        return estimate;
    }

    float3 mean_albedo(BsdfParams p)
    {
        return bsdf_mean_albedo(p);
    }

    // Directional albedo from the view of what `eval`'s `diffuse` holds: on the view's side,
    // diffuse reflection with the collapsed coat and fuzz's cosine lobe, and on the other, a
    // thin wall's diffuse transmission.
    float3 diffuse_reflection()
    {
        return max(estimate.diffuse - thin_diffuse_albedo, 0.0) + fold_diffuse;
    }

    float3 diffuse_transmission()
    {
        return thin_diffuse_albedo;
    }

    // What the coat and fuzz pass of `BsdfParams.emission` toward the view, 0 from inside.
    float3 emission_layer()
    {
        return emitted_layer;
    }

    float3 facing()
    {
        return n;
    }

    // BSDF x cos toward `wi`, over every non-delta lobe.
    [ForwardDifferentiable]
    float3 eval(no_diff float3 wi)
    {
        float density;
        float3 diffuse;
        return evaluate(local(wi), density, diffuse);
    }

    // `eval`, and in `diffuse` the share of the diffuse reflection and thin-walled diffuse
    // transmission lobes and of the collapsed coat and fuzz's cosine lobe.
    float3 eval(float3 wi, out float3 diffuse)
    {
        float density;
        return evaluate(local(wi), density, diffuse);
    }

    // `eval`, and in `density` what `pdf` gives for `wi`.
    float3 eval_and_pdf(float3 wi, out float density)
    {
        float3 diffuse;
        return evaluate(local(wi), density, diffuse);
    }

    // `eval_and_pdf`, and in `diffuse` the diffuse lobes' share `eval` gives.
    float3 eval_and_pdf(float3 wi, out float density, out float3 diffuse)
    {
        return evaluate(local(wi), density, diffuse);
    }

    // Whether `eval` gives 0 toward every direction: each lobe with a share is delta.
    bool specular_only()
    {
        bool glossy = (probability[SPECULAR] > 0.0 || probability[THIN_SPECULAR] > 0.0) && !mirror;
        bool coat = probability[COAT] > 0.0 && !coat_mirror;
        // At a mirror the walk lobe evaluates its multiple-scattering share alone.
        bool walk = probability[WALK] > 0.0 && !walk_apart && !(mirror && dms_ec == 0.0);
        return !(glossy || coat || walk || probability[FUZZ] > 0.0 || probability[DIFFUSE] > 0.0 || probability[METAL_MS] > 0.0
            || probability[THIN_DIFFUSE] > 0.0 || probability[DIELECTRIC_MS] > 0.0);
    }

    // The share of `draw`'s directions that come from lobes whose width across their narrower axis,
    // twice its alpha, is below `spread`: the specular lobe and the thin wall's specular
    // transmission at the base's alpha, and the coat at its own. The other lobes count as broad.
    float narrow_share(float spread)
    {
        float share = 0.0;
        if (2.0 * min(alpha.x, alpha.y) < spread)
            share += probability[SPECULAR] + probability[THIN_SPECULAR];
        if (class_has(CLASS_COAT) && may(MAY_COAT) && 2.0 * min(coat_alpha.x, coat_alpha.y) < spread)
            share += probability[COAT];
        return share;
    }

    // The density `sample` draws `wi` with, over every non-delta lobe.
    [ForwardDifferentiable]
    float pdf(no_diff float3 wi)
    {
        float density;
        float3 diffuse;
        evaluate(local(wi), density, diffuse);
        return density;
    }

    // `pdf` without the value: what a caller that picks among directions weighs one by before
    // it evaluates its pick. Each lobe `evaluate` adds has its density here.
    float density(float3 wi)
    {
        float3 l = local(wi);
        if (l.z == 0.0)
            return 0.0;
        if (!light_passes() && !(l.z > 0.0))
            return 0.0;
        float pdf = 0.0;
        if (class_has(CLASS_COAT) && may(MAY_COAT) && probability[COAT] > 0.0 && !coat_mirror)
        {
            float3 c = in_frame(l, coat_basis);
            if (c.z > 0.0)
                pdf += probability[COAT] * ggx_vndf_bounded_pdf(coat_v, c, coat_alpha);
        }
        if (class_has(CLASS_FUZZ) && may(MAY_FUZZ) && probability[FUZZ] > 0.0)
        {
            float3 f = in_frame(l, fuzz_basis);
            if (f.z > 0.0)
                pdf += probability[FUZZ] * ltc_eval(view_aligned(f, float2(fuzz_v.x, -fuzz_v.y)));
        }
        float diffuse_cos = dot(l, body);
        if (l.z > 0.0)
            pdf += probability[DIFFUSE] * max(diffuse_cos, 0.0) * INV_PI + probability[METAL_MS] * INV_TWO_PI;
        else if (class_has(CLASS_THIN | CLASS_SUBSURFACE))
        {
            float3 m = mirrored(l);
            pdf += probability[THIN_DIFFUSE] * max(-diffuse_cos, 0.0) * INV_PI;
            if (probability[THIN_SPECULAR] > 0.0 && !mirror)
                pdf += probability[THIN_SPECULAR] * ggx_vndf_bounded_pdf(v, m, alpha);
            if (lobe_may(WALK) && probability[WALK] > 0.0 && !walk_apart)
            {
                float lobe = walk_ms_share * INV_TWO_PI;
                if (class_has(CLASS_SUBSURFACE) && !mirror)
                {
                    Facet f = facet(l);
                    if (f.valid)
                        lobe += (1.0 - walk_ms_share) * f.d * g1v * f.jacobian;
                }
                pdf += probability[WALK] * lobe;
            }
        }
        if (probability[SPECULAR] > 0.0 && !mirror)
        {
            // Reflection drawn by the bounded visible normals takes no coefficient of the facet.
            if (bounded)
            {
                if (l.z > 0.0)
                    pdf += probability[SPECULAR] * ggx_vndf_bounded_pdf(v, l, alpha);
            }
            else if (l.z > 0.0 || class_has(CLASS_TRANSMISSION))
            {
                float lobe;
                float shape;
                specular_lobe(l, facet_coefficients(l), lobe, shape);
                pdf += probability[SPECULAR] * lobe;
            }
        }
        if (light_passes() && probability[DIELECTRIC_MS] > 0.0)
            pdf += probability[DIELECTRIC_MS] * INV_TWO_PI * dms_drawn(l.z);
        return pdf;
    }

    // The direction `sample` draws from three uniform numbers in [0, 1), before its value: a
    // caller that evaluates other directions too evaluates it among them (`eval_and_pdf` at
    // `wi`, unless it is `delta`) and makes the sample of it with `drawn_sample`.
    BsdfDraw draw(float3 u)
    {
        BsdfDraw r = BsdfDraw();
        float x = u.x;
        float selected;
        uint k = pick(x, selected);
        if (k == LOBES)
            return r;
        float2 uv = float2(x, u.y);
        float3 l = float3(0.0);
        uint lobe = LOBE_GLOSSY;
        // How far `l` lies on the lobe's side of its own frame, where that isn't (t, b, n).
        float facing = 0.0;
        // A delta direction: its coefficient and its probability within the lobe.
        bool delta = false;
        float3 w = float3(0.0);
        float within = 1.0;
        bool ok = true;
        // The walk's share drawn over the hemisphere.
        bool hemisphere = false;
        switch (k)
        {
        case COAT:
        {
            if (!class_has(CLASS_COAT) || !may(MAY_COAT))
                return r;
            delta = coat_mirror;
            float3 c = delta ? float3(-coat_v.xy, coat_v.z) : sample_ggx_vndf_bounded(coat_v, coat_alpha, uv);
            facing = c.z;
            l = own_frames ? mul(c, coat_basis) : c;
            w = float3(coat_presence * openpbr_fresnel(coat_eta, coat_v.z));
            lobe |= LOBE_REFLECTION;
            break;
        }
        case FUZZ:
        {
            if (!class_has(CLASS_FUZZ) || !may(MAY_FUZZ))
                return r;
            float3 f = sample_fuzz(uv);
            facing = f.z;
            l = own_frames ? mul(f, fuzz_basis) : f;
            lobe |= LOBE_REFLECTION;
            break;
        }
        case SPECULAR:
        {
            delta = mirror;
            if (!mirror && (bounded || !class_has(CLASS_TRANSMISSION)))
            {
                l = sample_ggx_vndf_bounded(v, alpha, uv);
                lobe |= LOBE_REFLECTION;
                break;
            }
            if (!class_has(CLASS_TRANSMISSION))
            {
                // A mirror of a class that lets no light through reflects.
                float3 rc, tc;
                coefficients(v.z, rc, tc);
                l = float3(-v.xy, v.z);
                lobe |= LOBE_REFLECTION;
                w = rc * layer * leaving(l) + fold;
                break;
            }
            float3 h = mirror ? float3(0.0, 0.0, 1.0) : openpbr_sample_aniso_ggx_smith_vndf(alpha, v, uv);
            float c = dot(v, h);
            float3 rc, tc;
            coefficients(abs(c), rc, tc);
            tc *= transmit;
            float pr = reflect_probability(rc, tc);
            if (c <= 0.0 || u.z < pr)
            {
                l = reflect(-v, h);
                lobe |= LOBE_REFLECTION;
                w = rc * layer * leaving(l) + fold;
                within = pr;
            }
            else
            {
                ok = openpbr_refract(v, h, c, eta_refraction, l);
                lobe |= LOBE_TRANSMISSION;
                w = tc * layer * leaving(l) * radiance_scale;
                within = 1.0 - pr;
            }
            break;
        }
        case WALK:
            if (!class_has(CLASS_SUBSURFACE))
                return r;
            lobe |= LOBE_TRANSMISSION | LOBE_VOLUME;
            if (u.z < walk_ms_share)
            {
                l = mirrored(sample_uniform_hemisphere(uv));
                hemisphere = true;
            }
            else
            {
                delta = mirror;
                float3 h = mirror ? float3(0.0, 0.0, 1.0) : openpbr_sample_aniso_ggx_smith_vndf(alpha, v, uv);
                ok = openpbr_refract(v, h, dot(v, h), eta_refraction, l);
                if (mirror)
                {
                    float3 rc, tc;
                    coefficients(v.z, rc, tc);
                    w = walk * tc * layer;
                    within = 1.0 - walk_ms_share;
                }
            }
            break;
        case DIELECTRIC_MS:
        {
            if (!light_passes())
                return r;
            float above = dms_drawn(1.0);
            bool up = uv.x < above;
            float z = up ? uv.x / above : (uv.x - above) / (1.0 - above);
            z = min(z, LARGEST_BELOW_ONE);
            l = sample_uniform_hemisphere(float2(z, uv.y));
            if (!up)
                l = mirrored(l);
            lobe |= up ? LOBE_REFLECTION : LOBE_TRANSMISSION;
            break;
        }
        case METAL_MS:
            l = sample_uniform_hemisphere(uv);
            lobe |= LOBE_REFLECTION;
            break;
        case DIFFUSE:
            l = sample_cosine_hemisphere(uv);
            lobe = LOBE_REFLECTION | LOBE_DIFFUSE;
            break;
        case THIN_SPECULAR:
            if (!class_has(CLASS_THIN))
                return r;
            delta = mirror;
            l = delta ? -v : mirrored(sample_ggx_vndf_bounded(v, alpha, uv));
            w = thin_specular * layer;
            lobe |= LOBE_TRANSMISSION;
            break;
        default:
            if (!class_has(CLASS_THIN))
                return r;
            l = mirrored(sample_cosine_hemisphere(uv));
            lobe = LOBE_TRANSMISSION | LOBE_DIFFUSE;
            break;
        }
        if ((lobe & LOBE_DIFFUSE) != 0)
            l = turned(l, float3(0.0, 0.0, 1.0), body);
        bool up = (lobe & LOBE_REFLECTION) != 0;
        bool from_coat = lobe_may(COAT) && k == COAT;
        bool from_fuzz = lobe_may(FUZZ) && k == FUZZ;
        bool layered = from_coat || from_fuzz;
        if (!ok || (layered ? facing <= 0.0 : up ? l.z <= 0.0 : l.z >= 0.0))
            return r;
        r.drawn = true;
        r.delta = delta;
        r.l = l;
        r.wi = normalize(from_local(l, t, bitangent(), n));
        r.lobe = delta ? (lobe & ~LOBE_GLOSSY) | LOBE_SPECULAR : lobe;
        r.component = k;
        r.weight = w;
        r.delta_pdf = selected * within;
        // The fuzz's LTC scales its cosine lobe across by 1 / a_inv.
        r.spread = delta ? 0.0
            : from_coat ? 2.0 * max(coat_alpha.x, coat_alpha.y)
            : from_fuzz ? min(1.0, 1.0 / fuzz_ltc.x)
            : k == SPECULAR || k == THIN_SPECULAR || (k == WALK && !hemisphere) ? 2.0 * max(alpha.x, alpha.y)
            : 1.0;
        return r;
    }

    // The sample of drawn direction `d`: a delta one from its coefficient, another from the
    // value `f`, density `pdf` and diffuse share `diffuse` the evaluation gave at `d.wi`.
    BsdfSample drawn_sample(BsdfDraw d, float3 f, float pdf, float3 diffuse)
    {
        BsdfSample r = no_sample();
        if (!d.drawn)
            return r;
        if (d.delta)
        {
            r.pdf = d.delta_pdf;
            r.weight = d.weight / r.pdf;
        }
        else
        {
            // Where the walk lobe is apart, a draw that walks takes that lobe's value and density
            // alone, as the evaluation gave the rest without it.
            if (class_has(CLASS_SUBSURFACE) && walk_apart && (d.lobe & LOBE_VOLUME) != 0)
            {
                f = walk_lobe(d.l, facet_coefficients(d.l), pdf) * layer * leaving(d.l);
                pdf *= probability[WALK];
                diffuse = float3(0.0);
            }
            if (!(pdf > 0.0))
                return r;
            r.pdf = pdf;
            r.weight = f / pdf;
            r.diffuse = diffuse / pdf;
        }
        r.wi = d.wi;
        r.lobe = d.lobe;
        r.component = d.component;
        r.spread = d.spread;
        return r;
    }

    // One direction from three uniform numbers in [0, 1).
    BsdfSample sample(float3 u)
    {
        BsdfDraw d = draw(u);
        float pdf = 0.0;
        float3 diffuse = float3(0.0);
        float3 f = float3(0.0);
        if (d.drawn && !d.delta)
            f = evaluate(d.l, pdf, diffuse);
        return drawn_sample(d, f, pdf, diffuse);
    }

    // What a scatter of the specular lobes, into the mirror or the refraction direction, spreads
    // a path's ray cone by, as `BsdfSample.spread` gives: nothing at a mirror.
    float mirror_spread()
    {
        return mirror ? 0.0 : 2.0 * max(alpha.x, alpha.y);
    }

    // How far apart f32 rounding leaves two draws of one delta direction: 16 roundings of unit
    // components each, over the refraction, the turn to world space and its normalize, on 3 axes.
    static const float DELTA_ROUNDING = 1.7320508 * 2.0 * 16.0 * 5.9604645e-8;

    // What a delta sample of `component` reaching `wi` has here: BSDF x cos over the
    // direction's measure, and in `chance` the probability `sample` draws it. Zero where this
    // BSDF's delta direction for that lobe is not `wi`, or the lobe is not delta.
    float3 delta_value(uint component, float3 wi, out float chance)
    {
        chance = 0.0;
        float3 l = local(wi);
        float3 own = float3(0.0);
        float3 w = float3(0.0);
        float selected;
        float within = 1.0;
        switch (component)
        {
        case COAT:
            selected = probability[COAT];
            if (!may(MAY_COAT) || !coat_mirror)
                return float3(0.0);
            own = float3(-coat_v.xy, coat_v.z);
            if (own_frames)
                own = mul(own, coat_basis);
            w = float3(coat_presence * openpbr_fresnel(coat_eta, coat_v.z));
            break;
        case SPECULAR:
        {
            if (!mirror)
                return float3(0.0);
            selected = probability[SPECULAR];
            float3 rc, tc;
            coefficients(v.z, rc, tc);
            tc *= transmit;
            float pr = reflect_probability(rc, tc);
            if (l.z > 0.0)
            {
                own = float3(-v.xy, v.z);
                w = rc * layer * leaving(own) + fold;
                within = pr;
            }
            else
            {
                if (!openpbr_refract(v, float3(0.0, 0.0, 1.0), v.z, eta_refraction, own))
                    return float3(0.0);
                w = tc * layer * leaving(own) * radiance_scale;
                within = 1.0 - pr;
            }
            break;
        }
        case THIN_SPECULAR:
            if (!mirror)
                return float3(0.0);
            selected = probability[THIN_SPECULAR];
            own = -v;
            w = thin_specular * layer;
            break;
        default:
            return float3(0.0);
        }
        // By distance, as the cosine between nearby wavelengths' refractions rounds to 1, and in
        // world space, where the frame's own error is the same in both.
        if (distance(normalize(from_local(own, t, bitangent(), n)), wi) > DELTA_ROUNDING)
            return float3(0.0);
        chance = selected * within;
        return w;
    }

    // A mirror's refraction of the view: its direction into `wi` and what `delta_value` gives
    // there, 0 where the surface is no mirror or reflects the view whole.
    float3 refraction(out float3 wi)
    {
        wi = float3(0.0);
        float3 l;
        if (!mirror || !openpbr_refract(v, float3(0.0, 0.0, 1.0), v.z, eta_refraction, l))
            return float3(0.0);
        float3 rc, tc;
        coefficients(v.z, rc, tc);
        wi = normalize(from_local(l, t, bitangent(), n));
        return tc * transmit * layer * leaving(l) * radiance_scale;
    }

    // The draw of a path that goes on along `wi`, straight through the surface's share of glass, in
    // place of a scatter. Its weight is what that share reflects and transmits together where it is
    // smooth, scaled as refraction scales radiance: `estimate` falls short of what rough glass
    // scatters, which is all of the light where it absorbs none. Light sampling through an ideal
    // window takes the same of it. What the coat and fuzz reflect themselves is left out.
    //
    // `stray` is the share of the weight that a solid's face reflects, which leaves it another way,
    // in the channel that passes most. It is 0 at a face that spreads light past the sun's disc,
    // whose paths go many ways, so that no pixel shows one alone.
    BsdfDraw straight_on(float3 wi, out float stray)
    {
        BsdfDraw r = BsdfDraw();
        r.drawn = glass > 0.0;
        r.delta = true;
        r.wi = wi;
        r.lobe = LOBE_TRANSMISSION | LOBE_SPECULAR;
        r.component = THIN_SPECULAR;
        float3 rc;
        float3 tc;
        coefficients(v.z, rc, tc);
        float3 reflected = reflect_transparent * (1.0 - tc);
        float3 passed = transmit * tc;
        if (sheet)
        {
            reflected = mirror ? float3(0.0) : reflect_const;
            passed = thin_specular;
        }
        passed *= leaving(-v);
        float3 taken = reflected * leaving(v) + passed;
        stray = sheet || mirror_spread() >= SUN_RADIUS ? 0.0 : 1.0 - max_component(passed / max(taken, 1e-6));
        r.weight = taken * layer * radiance_scale;
        r.delta_pdf = 1.0;
        return r;
    }

    // One direction into the subsurface medium from the walk lobe alone: `weight` is its
    // BSDF x cos over its own density. `pdf` is 0 when the material has no walk lobe.
    BsdfSample subsurface_entry(float3 u)
    {
        BsdfSample r = no_sample();
        if (all(walk == 0.0))
            return r;
        float3 l;
        bool specular = false;
        r.spread = 1.0;
        if (u.x < walk_ms_share)
        {
            l = mirrored(sample_uniform_hemisphere(u.yz));
        }
        else
        {
            float x = min((u.x - walk_ms_share) / (1.0 - walk_ms_share), LARGEST_BELOW_ONE);
            float3 h = mirror ? float3(0.0, 0.0, 1.0) : openpbr_sample_aniso_ggx_smith_vndf(alpha, v, float2(x, u.y));
            if (!openpbr_refract(v, h, dot(v, h), eta_refraction, l) || l.z >= 0.0)
                return r;
            specular = mirror;
            r.spread = specular ? 0.0 : 2.0 * max(alpha.x, alpha.y);
        }
        // The mirror's refraction and the walk lobe take their coefficients from one call.
        Facet m = Facet();
        if (!mirror)
            m = facet(l);
        if (specular || m.valid)
            coefficients(specular ? v.z : m.c, m.rc, m.tc);
        if (specular)
        {
            r.wi = normalize(from_local(l, t, bitangent(), n));
            r.pdf = 1.0 - walk_ms_share;
            r.weight = walk * m.tc * layer / r.pdf;
            r.lobe = LOBE_TRANSMISSION | LOBE_SPECULAR | LOBE_VOLUME;
            return r;
        }
        float pdf;
        float3 f = walk_lobe(l, m, pdf) * layer * leaving(l);
        if (!(pdf > 0.0))
            return r;
        r.wi = normalize(from_local(l, t, bitangent(), n));
        r.pdf = pdf;
        r.weight = f / pdf;
        r.lobe = LOBE_TRANSMISSION | LOBE_GLOSSY | LOBE_VOLUME;
        return r;
    }

    // Worked out where it is read and not kept: a path stage holds its BSDF where it holds the most.
    [TreatAsDifferentiable]
    float3 bitangent()
    {
        return cross(n, t);
    }

    [TreatAsDifferentiable]
    private float3 local(float3 wi)
    {
        return to_local(wi, t, bitangent(), n);
    }

    // The lobe for `x`, which is remapped to [0, 1) within it; LOBES when every lobe is empty.
    private uint pick(inout float x, out float selected)
    {
        float sum = 0.0;
        uint last = LOBES;
        selected = 0.0;
        [ForceUnroll]
        for (uint k = 0; k < LOBES; k++)
        {
            float p = probability[k];
            if (lobe_may(k) && p > 0.0)
            {
                selected = p;
                if (x < sum + p)
                {
                    x = min((x - sum) / p, LARGEST_BELOW_ONE);
                    return k;
                }
                last = k;
            }
            sum += p;
        }
        x = LARGEST_BELOW_ONE;
        return last;
    }

    // BSDF x cos, density and the diffuse lobes' share at local `l` over the non-delta lobes.
    [ForwardDifferentiable]
    private float3 evaluate(no_diff float3 l, out float pdf, out float3 diffuse_share)
    {
        pdf = 0.0;
        diffuse_share = float3(0.0);
        if (l.z == 0.0)
            return float3(0.0);
        float3 diffuse_base = float3(0.0);
        float3 diffuse_top = float3(0.0);
        float3 base = float3(0.0);
        float3 top = float3(0.0);
        float lobe_pdf;
        // Whether a surface here may have a coat and fuzz collapsed into `fold`.
        bool folds = lobe_may(COAT) || lobe_may(FUZZ);
        // The specular and walk lobes share the microfacet toward `l` and its coefficients.
        bool specular = probability[SPECULAR] > 0.0 && !mirror;
        bool metal_scatters = probability[METAL_MS] > 0.0 && l.z > 0.0;
        bool walks = class_has(CLASS_SUBSURFACE) && !(l.z > 0.0) && probability[WALK] > 0.0 && !walk_apart && !mirror;
        // A class that lets no light through has nothing below the surface.
        if (!light_passes() && !(l.z > 0.0))
            return float3(0.0);
        Facet micro = Facet();
        if ((specular && (l.z > 0.0 || (class_has(CLASS_TRANSMISSION) && any(transmit != 0.0)))) || walks || metal_scatters)
            micro = facet_coefficients(l);
        if (class_has(CLASS_COAT) && may(MAY_COAT) && probability[COAT] > 0.0 && !coat_mirror)
        {
            float3 c = in_frame(l, coat_basis);
            if (c.z > 0.0)
            {
                top += coat_lobe(c, lobe_pdf);
                pdf += probability[COAT] * lobe_pdf;
            }
        }
        if (class_has(CLASS_FUZZ) && may(MAY_FUZZ) && probability[FUZZ] > 0.0)
        {
            float3 f = in_frame(l, fuzz_basis);
            if (f.z > 0.0)
            {
                top += fuzz_lobe(f, lobe_pdf);
                pdf += probability[FUZZ] * lobe_pdf;
            }
        }
        float diffuse_cos = dot(l, body);
        if (l.z > 0.0)
        {
            if (probability[DIFFUSE] > 0.0 && diffuse_cos > 0.0)
            {
                diffuse_base += eon(diffuse, l, diffuse_cos) * diffuse_cos;
                if (folds)
                {
                    diffuse_top = fold_diffuse * diffuse_cos * INV_PI;
                    top += diffuse_top;
                }
                pdf += probability[DIFFUSE] * diffuse_cos * INV_PI;
            }
            if (metal_scatters)
            {
                base += metal_ms(max(l.z, MIN_COS), micro);
                pdf += probability[METAL_MS] * INV_TWO_PI;
            }
        }
        else if (class_has(CLASS_THIN | CLASS_SUBSURFACE))
        {
            float3 m = mirrored(l);
            if (probability[THIN_DIFFUSE] > 0.0 && diffuse_cos < 0.0)
            {
                diffuse_base += eon(thin_diffuse, l, diffuse_cos) * -diffuse_cos;
                pdf += probability[THIN_DIFFUSE] * -diffuse_cos * INV_PI;
            }
            if (probability[THIN_SPECULAR] > 0.0 && !mirror)
            {
                base += thin_specular * ggx_reflection(m, lobe_pdf);
                pdf += probability[THIN_SPECULAR] * lobe_pdf;
            }
            if (lobe_may(WALK) && probability[WALK] > 0.0 && !walk_apart)
            {
                base += walk_lobe(l, micro, lobe_pdf);
                pdf += probability[WALK] * lobe_pdf;
            }
        }
        if (specular)
        {
            float shape;
            base += specular_lobe(l, micro, lobe_pdf, shape);
            if (folds)
                top += fold * shape;
            pdf += probability[SPECULAR] * lobe_pdf;
        }
        if (light_passes() && probability[DIELECTRIC_MS] > 0.0)
        {
            base += (l.z > 0.0 ? dms_reflect : dms_transmit * radiance_scale) * dielectric_ms(l.z, class_has(CLASS_THIN) && sheet) * abs(l.z) * INV_PI;
            pdf += probability[DIELECTRIC_MS] * INV_TWO_PI * dms_drawn(l.z);
        }
        float3 below = layer * leaving(l);
        diffuse_share = diffuse_base * below + diffuse_top;
        return top + (base + diffuse_base) * below;
    }

    // GGX reflection with a white coefficient, D G / (4 cos_v), and its bounded sampling density.
    [TreatAsDifferentiable]
    private float ggx_reflection(float3 l, out float pdf)
    {
        float3 h = normalize(v + l);
        pdf = ggx_vndf_bounded_pdf(v, l, alpha);
        return openpbr_eval_aniso_ggx(h, alpha) * g1v
            * openpbr_eval_aniso_smith_g1(l, alpha) / (4.0 * v.z);
    }

    // The microfacet toward local `l`, without its coefficients: the half vector's for `l` above
    // the surface, else the one that refracts the view into `l`.
    [TreatAsDifferentiable]
    private Facet facet(float3 l)
    {
        Facet f = Facet();
        if (l.z > 0.0)
        {
            float3 h = normalize(v + l);
            f.d = openpbr_eval_aniso_ggx(h, alpha);
            f.c = abs(dot(v, h));
            f.g1 = openpbr_eval_aniso_smith_g1(l, alpha);
            f.valid = true;
            return f;
        }
        f.c = refraction(l, f.jacobian);
        f.valid = f.jacobian != 0.0;
        if (f.valid)
        {
            f.d = openpbr_eval_aniso_ggx(refraction_half(l), alpha);
            f.g1 = openpbr_eval_aniso_smith_g1(l, alpha);
        }
        return f;
    }

    // `facet`, with its coefficients where it is valid.
    [TreatAsDifferentiable]
    private Facet facet_coefficients(float3 l)
    {
        Facet f = facet(l);
        if (f.valid)
            coefficients(f.c, f.rc, f.metallic, f.tc);
        return f;
    }

    // The white reflection D G / (4 cos_v) of a `facet` above the surface, with the separable
    // Smith term.
    [TreatAsDifferentiable]
    private float reflection_shape(Facet m)
    {
        return m.d * g1v * m.g1 / (4.0 * v.z);
    }

    // The height-correlated Smith term over the separable one toward a direction of masking `g1`.
    [TreatAsDifferentiable]
    private float correlated(float g1)
    {
        return 1.0 / (g1v + g1 - g1v * g1);
    }

    // The specular lobe below the layers toward `l`, with its `facet` and coefficients, and in
    // `shape` the white reflection the collapsed layers' `fold` scales.
    [TreatAsDifferentiable]
    private float3 specular_lobe(float3 l, Facet m, out float pdf, out float shape)
    {
        pdf = 0.0;
        shape = 0.0;
        if (l.z > 0.0)
        {
            if (bounded)
                pdf = ggx_vndf_bounded_pdf(v, l, alpha);
            else
                pdf = reflect_probability(m.rc, m.tc * transmit) * m.d * g1v / (4.0 * v.z);
            shape = reflection_shape(m);
            float3 rc = m.rc;
            if (metal > 0.0)
                rc += m.metallic * (correlated(m.g1) - 1.0);
            return rc * shape;
        }
        if (all(transmit == 0.0) || !m.valid)
            return float3(0.0);
        float3 tc = m.tc * transmit;
        pdf = (1.0 - reflect_probability(m.rc, tc)) * m.d * g1v * m.jacobian;
        return m.d * g1v * m.g1 * m.jacobian * tc * radiance_scale;
    }

    // Subsurface transmission toward `l` below the surface, with its `facet` and coefficients:
    // GGX refraction plus its share of the dielectric multiple scattering.
    [TreatAsDifferentiable]
    private float3 walk_lobe(float3 l, Facet m, out float pdf)
    {
        pdf = walk_ms_share * INV_TWO_PI;
        float3 f = walk * dielectric_ms(l.z, false) * abs(l.z) * INV_PI;
        if (mirror || !m.valid)
            return f;
        pdf += (1.0 - walk_ms_share) * m.d * g1v * m.jacobian;
        return f + m.d * g1v * m.g1 * m.jacobian * walk * m.tc;
    }

    private float3 refraction_half(float3 l)
    {
        return -normalize(v + l * eta_refraction);
    }

    // |v.h| for the microfacet that refracts the view into `l`, and the Jacobian
    // eta^2 |v.h| |l.h| / ((v.h + eta l.h)^2 cos_v); 0 when no microfacet does.
    private float refraction(float3 l, out float jacobian)
    {
        jacobian = 0.0;
        float3 h = refraction_half(l);
        if ((eta_refraction >= 1.0) != (h.z > 0.0))
            return 0.0;
        float c = dot(v, h);
        float lc = dot(l, h);
        if (c * lc >= 0.0)
            return 0.0;
        float denom = c + eta_refraction * lc;
        jacobian = eta_refraction * eta_refraction * abs(c) * abs(lc) / (denom * denom * v.z);
        return abs(c);
    }

    // `l` in a layer's frame.
    [TreatAsDifferentiable]
    private float3 in_frame(float3 l, float3x3 basis)
    {
        return own_frames ? mul(basis, l) : l;
    }

    // `l` in the coat's frame.
    [TreatAsDifferentiable]
    private float3 coat_lobe(float3 l, out float pdf)
    {
        float3 h = normalize(coat_v + l);
        float d = openpbr_eval_aniso_ggx(h, coat_alpha);
        float g = openpbr_eval_aniso_smith_g1(coat_v, coat_alpha) * openpbr_eval_aniso_smith_g1(l, coat_alpha);
        pdf = ggx_vndf_bounded_pdf(coat_v, l, coat_alpha);
        return float3(coat_presence * d * g * openpbr_fresnel(coat_eta, abs(dot(coat_v, h))) / (4.0 * coat_v.z));
    }

    // `l` in the fuzz's frame.
    [TreatAsDifferentiable]
    private float3 fuzz_lobe(float3 l, out float pdf)
    {
        pdf = ltc_eval(view_aligned(l, float2(fuzz_v.x, -fuzz_v.y)));
        return fuzz_presence * fuzz_ltc.z * fuzz_tint * pdf;
    }

    private float ltc_eval(float3 l)
    {
        float a_inv = fuzz_ltc.x;
        float3 o = float3(a_inv * l.x + fuzz_ltc.y * l.z, a_inv * l.y, l.z);
        float len2 = dot(o, o);
        if (len2 == 0.0 || a_inv == 0.0 || l.z <= 0.0)
            return 0.0;
        float k = a_inv / len2;
        return INV_PI * l.z * k * k;
    }

    private float3 sample_fuzz(float2 uv)
    {
        float3 o = sample_cosine_hemisphere(uv);
        float a = 1.0 / fuzz_ltc.x;
        float3 l = normalize(float3(o.x * a - o.z * fuzz_ltc.y * a, o.y * a, o.z));
        return view_aligned(l, fuzz_v.xy);
    }

    // The diffuse base of albedo `rho` toward `l`, whose cosine from `body` is `c`, or of a thin wall
    // through it, toward the other side.
    [TreatAsDifferentiable]
    private float3 eon(float3 rho, float3 l, float c)
    {
        // `openpbr_f_EON` reads the two directions' cosines and the dot product of what they have
        // across the normal, which these vectors hold without being unit. Rounding can take that
        // product below -1, where the roughest base's value would be negative.
        float across = max(dot(v, l) - dot(v, body) * c, -1.0);
        return openpbr_f_EON(rho, diffuse_roughness, float3(1.0, 0.0, max(dot(v, body), MIN_COS)), float3(across, 0.0, abs(c)), false) * diffuse_comp;
    }

    // The metal's multiple scattering toward the direction of facet `m`, of cosine `c` above 0.
    [ForwardDifferentiable]
    private float3 metal_ms(no_diff float c, no_diff Facet m)
    {
        float light2 = c * c;
        float g1 = m.g1;
        if (may(MAY_ANISOTROPY))
            g1 = 2.0 * c / (c + sqrt(light2 + no_diff sq(alpha_iso) * (1.0 - light2)));
        float ec = no_diff openpbr_look_up_ideal_metal_energy_complement(alpha_iso, c);
        float complement = no_diff metal_multiple.complement(ec, g1);
        float wide = min(metal_view_wide * metal_multiple.wide_part(complement, light2, g1) * c, 1.0) * INV_PI;
        float near = (metal_multiple.near_part(metal_view_slant, no_diff MetalMultiple.slant(complement, light2)) + metal_streak)
            * reflection_shape(m) * correlated(m.g1);
        float3 fresnel_l = metal_multiple.fresnel(f0, f82, c);
        return metal * metal_multiple.between(metal_view_fresnel, fresnel_l, g1v, g1) * (wide + near);
    }

    // The share of the dielectric multiple scattering's draws that go to the side of cosine
    // `cos_l`: below the surface its transmission's share, where it transmits any. A walk's
    // light below is the walk lobe's, whose draws alone start walks.
    [TreatAsDifferentiable]
    private float dms_drawn(float cos_l)
    {
        float below = light_passes() && any(dms_transmit > 0.0) ? 1.0 - dms_ratio : 0.0;
        return cos_l > 0.0 ? 1.0 - below : below;
    }

    // The wide part of the dielectric multiple scattering toward cosine `cos_l` (negative below), in
    // adobe's shape, its side's share included. The two lobes of a thin wall (`thin`) are the reflection of
    // one white GGX mirror, below the sheet mirrored through it, so they lose what a white metal
    // does.
    [TreatAsDifferentiable]
    private float dielectric_ms(float cos_l, bool thin)
    {
        float energy = dms_ec * (cos_l > 0.0 ? dms_ratio : 1.0 - dms_ratio);
        if (energy == 0.0)
            return 0.0;
        float c = abs(cos_l);
        float eta = cos_l > 0.0 ? eta_refraction : 1.0 / eta_refraction;
        float complement = 0.0;
        if (thin)
            complement = openpbr_look_up_ideal_metal_energy_complement(alpha_iso, c);
        else if (class_has(CLASS_TRANSMISSION | CLASS_SUBSURFACE))
            complement = openpbr_look_up_ideal_dielectric_energy_complement(eta, alpha_iso, c);
        return min(energy * complement / (cos_l > 0.0 ? dms_average_above : dms_average_below), 1.0 / c);
    }

    // Reflection coefficient and transmission factor (before the transmission scale) at
    // microfacet cosine `c`, with the thin film.
    void coefficients(float c, out float3 reflection, out float3 transmission)
    {
        float3 metallic;
        coefficients(c, reflection, metallic, transmission);
    }

    // The same, with the metal's part of the reflection in `metallic`.
    void coefficients(float c, out float3 reflection, out float3 metallic, out float3 transmission)
    {
        float ft = openpbr_fresnel(eta_transparent, c);
        // The two differ only from inside.
        float fo = ft;
        if (eta_opaque != eta_transparent)
            fo = openpbr_fresnel(eta_opaque, c);
        reflection = reflect_opaque * fo;
        if (light_passes())
            reflection += reflect_transparent * ft;
        metallic = float3(0.0);
        if (metal > 0.0)
            metallic = metal * openpbr_metal_schlick_with_f82_tint(f0, f82, c);
        reflection += metallic;
        transmission = float3(1.0 - ft);
        if (class_has(CLASS_FILM) && may(MAY_FILM) && film > 0.0)
        {
            bool dielectric = any(reflect_transparent > 0.0) || any(reflect_opaque > 0.0);
            FilmReflectance r = film_reflectance(
                c, film_exterior, film_ior, film_interior, f0, f82, dielectric, metal > 0.0, film_thickness);
            float3 dielectric_film = r.dielectric;
            float3 film_reflection = (reflect_transparent + reflect_opaque) * dielectric_film + metal * r.metal;
            reflection = lerp(reflection, film_reflection, film);
            metallic = lerp(metallic, metal * r.metal, film);
            transmission = lerp(transmission, saturate(1.0 - dielectric_film), film);
        }
        if (light_passes())
            reflection += reflect_const;
    }

    // The coat's color on light leaving the base toward local `l`.
    [TreatAsDifferentiable]
    float3 leaving(float3 l)
    {
        if (!(class_has(CLASS_COAT) && may(MAY_COAT)) || (inside ? l.z >= 0.0 : l.z <= 0.0))
            return float3(1.0);
        return passage(abs(in_frame(l, coat_basis).z));
    }

    // The coat's color along a direction at cosine `c` > 0 outside the base.
    float3 passage(float c)
    {
        return coat_passage(coat_tint, coat_eta, coat_tint_presence, c);
    }
}

// The color of a coat of `color`, relative IOR `eta` and weight `presence` along a direction at
// cosine `c` > 0 outside the base.
float3 coat_passage(float3 color, float eta, float presence, float c)
{
    if (presence == 0.0 || all(color >= 1.0))
        return float3(1.0);
    return lerp(float3(1.0), coat_transmittance(color, eta, c), presence);
}

// The transmittance of one passage through a coat of relative IOR `eta`, along a direction at
// cosine `c` > 0 outside it. `color` is OpenPBR's `coat_color`, the square of this at `c` = 1
// for light in and back out.
float3 coat_transmittance(float3 color, float eta, float c)
{
    float s2 = (1.0 - c * c) / (eta * eta);
    float refracted = sqrt(max(0.0, 1.0 - s2));
    // sqrt(color) to the power 1 / refracted, as one power.
    return pow(max(color, 0.0), float3(0.5 / max(refracted, 1e-6)));
}

// A specular microfacet toward a direction: GGX's density `d` there, its cosine `c` to the view,
// the direction's Smith masking `g1`, the refraction Jacobian below the surface, and the
// coefficients at `c`, which callers fill.
// Not `valid` where no microfacet refracts the view into the direction.
public struct Facet
{
    float d;
    float c;
    float g1;
    float jacobian;
    bool valid;
    float3 rc;
    float3 metallic;            // the metal's part of `rc`
    float3 tc;
}

public BsdfSample no_sample()
{
    BsdfSample r;
    r.wi = float3(0.0);
    r.weight = float3(0.0);
    r.diffuse = float3(0.0);
    r.pdf = 0.0;
    r.lobe = 0;
    r.component = LOBES;
    r.spread = 0.0;
    return r;
}

float reflect_probability(float3 reflection, float3 transmission)
{
    float r = max_component(reflection);
    float t = max_component(transmission);
    // The quotient can round to above 1, which would leave the transmission a negative share.
    return r + t > 0.0 ? min(r / (r + t), 1.0) : 1.0;
}

// `l` mirrored through the surface plane.
[TreatAsDifferentiable]
float3 mirrored(float3 l)
{
    return float3(l.xy, -l.z);
}

// `l` rotated about +z by the azimuth of `xy`.
float3 view_aligned(float3 l, float2 xy)
{
    float r2 = dot(xy, xy);
    if (r2 == 0.0)
        return l;
    float k = rsqrt(r2);
    float c = xy.x * k;
    float s = xy.y * k;
    return float3(c * l.x - s * l.y, c * l.y + s * l.x, l.z);
}

// The normal a surface's specular reflection shades about, seen along `wo`: its shading normal `n`,
// but where a tilt away from the geometric normal `ng` turns the view's mirror direction below the
// surface, where the light would be lost, the normal between the two that keeps it just above.
// Seen from behind, `n`. All are unit.
float3 reflection_normal(float3 n, float3 ng, float3 wo)
{
    float level = dot(n, ng);
    float above = dot(ng, wo);
    float facing = dot(n, wo);
    // Reflection stays as low over the surface as the view may lie.
    float lowest = min(0.9 * above, MIRROR_CLEARANCE);
    if (level > LEVEL_COS || !(above > 0.0) || !(facing > 0.0) || 2.0 * facing * level - above >= lowest)
        return n;
    // A normal at an angle a from `ng` toward `tilt` mirrors the view to the height
    // x sin 2a + above cos 2a: `twice` is the (sin 2a, cos 2a) where that first falls to `lowest`.
    float3 tilt = normalize(n - level * ng);
    float x = dot(wo, tilt);
    float r2 = x * x + above * above;
    float s = sqrt(r2 - lowest * lowest);
    float2 twice = float2(lowest * x + s * above, lowest * above - s * x) / r2;
    return normalize(twice.x * tilt + (1.0 + twice.y) * ng);
}

// Raises the normal `n` of a frame with tangent `t` to its `reflection_normal`, and turns `t` with
// it. Whether that moved them.
bool raise_frame(inout float3 n, inout float3 t, float3 ng, float3 wo)
{
    float3 raised = reflection_normal(n, ng, wo);
    if (all(raised == n))
        return false;
    t = turned(t, n, raised);
    n = raised;
    return true;
}

// `v` leaned up to the smallest view cosine.
float3 leaned(float3 v)
{
    if (v.z >= MIN_COS)
        return v;
    float r2 = dot(v.xy, v.xy);
    return r2 > 0.0 ? float3(v.xy * sqrt((1.0 - MIN_COS * MIN_COS) / r2), MIN_COS) : float3(0.0, 0.0, 1.0);
}

// The sheen LTC (a_inv, b_inv, albedo) at roughness `alpha` and view cosine `mu`, filtered as
// the reference filters it.
float3 ltc_coeffs(float alpha, float mu)
{
    OpenPBR_FuzzLobe_CoatingLobe_AggregateLobe lobe = {};
    lobe.alpha = alpha;
    return openpbr_disney_sheen_fetch_coeffs(lobe, float3(0.0, 0.0, mu));
}

float sq(float x)
{
    return x * x;
}

float fourth_root(float x)
{
    return sqrt(sqrt(x));
}

// 8-point Gauss-Legendre nodes on [0, 1], and their weights times 2 mu.
static const float GAUSS8_NODES[8] = { 0.019855072, 0.10166676, 0.2372338, 0.40828268,
                                       0.5917173, 0.7627662, 0.8983332, 0.9801449 };
static const float GAUSS8_ALBEDO_WEIGHTS[8] = { 0.0020098999, 0.02260876, 0.07442182, 0.14807751,
                                                0.21460628, 0.23928483, 0.19977228, 0.09921864 };

// The hemispherical albedo of the Fresnel factor of relative IOR `eta`, 2 ∫ F(mu) mu dmu, which
// OpenPBR's coat darkening reads. Above 1 the integrand is smooth, and Gauss-Legendre over mu
// stays within 1e-4 at any IOR; below 1 the albedo follows from reciprocity,
// 1 - eta^2 (1 - E(1 / eta)) (d'Eon, "A Hitchhiker's Guide to Multiple Scattering", eq. 11.12).
float fresnel_albedo(float eta)
{
    float e = eta < 1.0 ? 1.0 / eta : eta;
    float albedo = 0.0;
    [unroll]
    for (uint i = 0; i < 8; i++)
        albedo += GAUSS8_ALBEDO_WEIGHTS[i] * openpbr_fresnel(e, GAUSS8_NODES[i]);
    return eta < 1.0 ? 1.0 - sq(eta) * (1.0 - albedo) : albedo;
}

// `fresnel_albedo` to within 0.01 from one fraction: the fit of Kulla and Conty, "Revisiting
// Physically Based Shading at Imageworks" (2017).
float fresnel_albedo_fit(float eta)
{
    float e = eta < 1.0 ? 1.0 / max(eta, 1e-3) : eta;
    float albedo = (e - 1.0) / (4.08567 + 1.00071 * e);
    return eta < 1.0 ? 1.0 - sq(eta) * (1.0 - albedo) : albedo;
}

// `IBsdf.mean_albedo` of a surface of `p`.
public float3 bsdf_mean_albedo(BsdfParams p)
{
    float3 body = (1.0 - p.transmission_weight) * lerp(p.base_color, p.subsurface_color, p.subsurface_weight);
    float3 dielectric = lerp(body, p.specular_color, fresnel_albedo_fit(bsdf_base_ior(p)));
    float3 albedo = lerp(dielectric, saturate(p.specular_weight) * p.base_color, p.metalness);
    if (may(MAY_COAT) && (p.flags & BSDF_COAT) != 0)
    {
        float3 tint = lerp(float3(1.0), p.coat_color, p.coat_weight);
        albedo = lerp(albedo * tint, float3(1.0), p.coat_weight * fresnel_albedo_fit(p.coat_ior));
    }
    if (may(MAY_FUZZ) && (p.flags & BSDF_FUZZ) != 0)
    {
        // Within 0.02 of the fuzz table's albedo, averaged over all directions.
        float fuzz = sq(p.fuzz_roughness) * (0.53 - 0.06 * p.fuzz_roughness);
        albedo = lerp(albedo, p.fuzz_color, p.fuzz_weight * fuzz);
    }
    return albedo;
}

// A thin wall's tint along the refracted path, from its tint at normal incidence.
float3 view_tint(float3 tint, bool thin, float c, float eta)
{
    if (!thin)
        return tint;
    float s2 = (1.0 - c * c) / (eta * eta);
    if (s2 >= 1.0)
        return float3(0.0);
    return pow(max(tint, 0.0), float3(rsqrt(1.0 - s2)));
}

// A smooth thin window's transmittance, from the Fresnel reflectances `front` and `back` of its
// faces and `c` the tint of one passage between them: the light that enters the front face and
// leaves the back one, after any bounces between them, tinted on every passage (OpenPBR's
// thin-walled translucent base). With equal faces and `c` = 1 this is 1 -
// `openpbr_thin_wall_fresnel`. A tint above the spec's range of 1 would make the sum diverge, so
// it counts as 1. The sum is 0 / 0 for an untinted window whose faces reflect everything, which
// nothing enters.
float3 window_transmittance(float3 front, float3 back, float3 c)
{
    c = saturate(c);
    return (1.0 - front) * (1.0 - back) * c / max(1.0 - c * c * front * back, 1e-20);
}

// The reflectance of the window of `window_transmittance`: the front face's, and what the back
// face returns through it. `specular_color` tints the first alone, as the spec has it.
float3 window_reflectance(float3 front, float3 back, float3 c, float3 specular_color)
{
    c = saturate(c);
    return specular_color * front + (1.0 - front) * (1.0 - front) * c * c * back / max(1.0 - c * c * front * back, 1e-20);
}

// The Fresnel reflectance of the front face of a thin wall of IOR `ior`, for light at cosine `mu`
// in the medium of IOR `exterior_ior`: `bare`, the back face's, where no coat covers it, and
// against the coat of IOR `coat_ior`, which bends the light, where one does. Each counts by the
// light that gets there: a coat of weight `coat_weight` reflects `coat_reflected` of all of it.
// The spec ("Total internal reflection") suggests weighing them by `coat_weight` alone, which
// strays from the coverage it approximates where the coat reflects much.
float front_face_fresnel(float bare, float ior, float coat_ior, float coat_weight, float coat_reflected, float exterior_ior, float mu)
{
    coat_ior = max(coat_ior, MIN_IOR);
    float s2 = (1.0 - mu * mu) * sq(exterior_ior / coat_ior);
    // `openpbr_fresnel` reflects nothing between equal IORs, at any cosine.
    float coated = s2 < 1.0 ? openpbr_fresnel(ior / coat_ior, sqrt(1.0 - s2)) : 1.0;
    // GPUs may round the quotient past 1, which takes the reflectance below 0 where the coat's IOR
    // is the wall's.
    float covered = min((coat_weight - coat_reflected) / max(1.0 - coat_reflected, 1e-6), 1.0);
    return lerp(bare, coated, covered);
}

// The energy a white metal's single scattering loses toward `v`, in the frame of `alpha`. The
// tables hold isotropic metals, and `alpha_iso` is the root mean square of `alpha`. An anisotropic
// metal's microfacets shadow the view as an isotropic one's of alpha.x would at cosine `c`. The
// constants are fitted to the loss integrated over the visible normals, mostly from below, for
// white metals and for the clear thin walls and dielectrics that take it too. With them a white metal
// gains at most 0.6% of its light and loses 1% on average, at most 4% where the view's cosine is
// over 0.4, and up to 9% at flat views across the grooves of a rough one. A clear thin wall loses up
// to 5% there.
float metal_energy_complement(float alpha_iso, float2 alpha, float3 v)
{
    float a = alpha_iso;
    float c = v.z;
    float scale = 1.0;
    if (may(MAY_ANISOTROPY) && alpha.x != alpha.y)
    {
        float ratio = alpha.y / alpha.x;
        float3 stretched = normalize(float3(v.x, ratio * v.y, v.z));
        c = stretched.z;
        float across = sq(stretched.y);
        a += (alpha.x - alpha_iso) * max(1.0 - 2.0 * alpha.x, 0.0) * (1.0 - c * c);
        float k = -0.78 + 0.68 * c + 0.6 * across - 1.01 * alpha.x * c * sq(across) + 0.09 * sq(ratio)
            + sq(alpha.x) * (0.29 - 0.37 * c);
        scale += (alpha.x / alpha_iso - 1.0) * k;
    }
    return openpbr_look_up_ideal_metal_energy_complement(a, c) * scale;
}

// The energy an opaque dielectric's single scattering passes to its base from `v`, in the frame of
// `alpha`, where a white metal's loses `metal_ec`. The tables hold isotropic interfaces. An
// anisotropic one's microfacets tilt toward the view much as an isotropic one's of the alpha along
// the view do, and average its Fresnel factor. Those that tilt further across the view face it less,
// which raises that factor as a lower alpha does.
float opaque_dielectric_energy_complement(float eta, float alpha_iso, float2 alpha, float3 v, float metal_ec)
{
    // An index-matched layer reflects nothing, where the tables read a little below 1.
    if (eta == 1.0)
        return 1.0;
    float sin2 = dot(v.xy, v.xy);
    bool isotropic = !may(MAY_ANISOTROPY) || alpha.x == alpha.y || sin2 == 0.0;
    float a = alpha_iso;
    if (!isotropic)
    {
        float2 slope = alpha * v.xy;
        float along2 = dot(slope, slope) / sin2;
        float across2 = dot(alpha, alpha) - along2;
        a = sqrt(along2 * (1.0 + along2) / (1.0 + across2));
    }
    float complement = openpbr_look_up_opaque_dielectric_energy_complement(eta, a, v.z);
    if (isotropic)
        return complement;
    // Past the tables' IORs the look-up takes all of the complement toward 0, also the part that
    // the microfacets shadow, which no IOR changes.
    float lost = openpbr_look_up_ideal_metal_energy_complement(a, v.z);
    float shadowed = openpbr_extrapolate_table_value_beyond_ior_max_if_needed(lost, eta);
    float passed = max(complement - shadowed, 0.0) / (1.0 - lost);
    return 1.0 - (1.0 - passed) * (1.0 - metal_ec);
}

// The energy a dielectric interface at relative IOR `eta` and of GGX alphas `alpha`, root mean
// square `alpha_iso`, reflects toward `v`, in the frame of `alpha`.
float dielectric_energy(float eta, float alpha_iso, float2 alpha, float3 v)
{
    if (alpha_iso < MIRROR_ALPHA)
        return openpbr_fresnel(eta, v.z);
    float metal_ec = !may(MAY_ANISOTROPY) || alpha.x == alpha.y ? 0.0 : metal_energy_complement(alpha_iso, alpha, v);
    return 1.0 - opaque_dielectric_energy_complement(eta, alpha_iso, alpha, v, metal_ec);
}

// The share of the light a rough opaque dielectric reflects after more than one microfacet, over
// the average Fresnel factor `f` its single scattering meets, seen at cosine `mu`, where that
// loses `metal_ec` of the light between the microfacets. The factor on that loss is fitted to
// Heitz et al.'s random walk, and is 1 for an interface that reflects everything.
float3 opaque_dielectric_ms(float3 f, float metal_ec, float mu)
{
    float3 factor = lerp(0.28, 1.0, f * f) + 0.032 * (1.0 - f) * (1.0 - mu) / ((f + 0.044) * (mu + 0.077));
    return metal_ec * (1.0 - metal_ec * (1.0 - f)) * factor;
}

// The alpha of the isotropic dielectric, as the tables hold, whose single scattering loses about as
// much toward `v` as one of GGX alphas `alpha`, root mean square `alpha_iso` and relative IOR `eta`.
// Without refraction the loss is the shadowing along the view's azimuth alone, and the more the
// light turns, the more the other azimuths count. Fitted to the loss integrated over the visible
// normals.
float dielectric_loss_alpha(float alpha_iso, float2 alpha, float3 v, float eta)
{
    float across = dot(v.xy, v.xy);
    if (!may(MAY_ANISOTROPY) || alpha.x == alpha.y || across == 0.0)
        return alpha_iso;
    float2 seen = alpha * v.xy;
    return sqrt(lerp(sq(alpha_iso), dot(seen, seen) / across, (1.0 - v.z) / (1.0 + abs(log(eta)))));
}

// The share of the light a rough interface of relative IOR `eta` scatters more than once between its
// microfacets that it reflects, seen at cosine `mu`; the rest passes. Fitted to Heitz et al.'s
// random walk. Out of the denser side the share falls toward the normal, where more facets pass
// light.
float dielectric_ms_reflected(float eta, float alpha, float mu)
{
    if (eta >= 1.0)
        return (eta - 1.0) / (eta - 1.0 + exp(4.0 * sqrt(alpha) - 0.5));
    // 0 at equal IORs, and the squared cosine of the critical angle.
    float critical2 = 1.0 - eta * eta;
    return critical2 / (critical2 + exp((1.6 * alpha + 3.8 * eta * eta) * mu - 4.2));
}

// `p` without coat, fuzz and thin film, for deeper path vertices: the base keeps their
// complement and the coat's color, and their directional albedo moves onto the base
// specular lobe and a cosine lobe (the `FOLD_*` shares), so the directional albedo from the
// view is kept.
public BsdfParams bsdf_collapse(BsdfParams p)
{
    p.flags = (p.flags | BSDF_COLLAPSED) & ~BSDF_THIN_FILM;
    return p;
}

// The IOR of `p`'s base in vacuum, its specular weight applied as a change of IOR.
public float bsdf_base_ior(BsdfParams p)
{
    return openpbr_apply_specular_weight_to_ior(p.specular_ior, p.specular_weight);
}

// The interior medium of a subsurface material: adobe's mapping from color and radius, whose
// albedo (van de Hulst's) a walk replaces with `walk_volume`'s.
public SubsurfaceVolume bsdf_subsurface_volume(BsdfParams p)
{
    OpenPBR_HomogeneousVolume m = openpbr_create_subsurface_volume_from_openpbr_params(
        1.0, p.subsurface_radius, p.subsurface_color, p.subsurface_anisotropy);
    SubsurfaceVolume r;
    r.extinction = m.extinction_coefficient;
    r.albedo = m.albedo;
    r.anisotropy = m.anisotropy;
    return r;
}

// The share of what a subsurface walk carries to its material's surface that leaves toward `wi`
// (unit, on the side of shading normal `n`): the coat's color along `wi`, and nothing more of the
// layers above the medium. OpenPBR scales the subsurface by the specular layer's, coat's and
// fuzz's albedo complements at the view alone, its non-reciprocal albedo scaling: the walk's entry
// takes them, and its `subsurface_color` is what comes back out of a semi-infinite medium of that
// color through the boundary, (1 - E_spec) C, so the exit doesn't take them again. Seen head-on a
// thick medium then returns what `bsdf_subsurface_diffuse`, its limit at a vanishing mean free
// path, does. 0 for materials without a walk lobe.
public float3 bsdf_walk_exit(BsdfParams p, float3 n, float3 wi)
{
    float sss = (1.0 - p.transmission_weight) * (1.0 - p.metalness) * p.subsurface_weight;
    if ((p.flags & BSDF_THIN_WALLED) != 0 || !(sss > 0.0) || !(dot(n, wi) > 0.0))
        return float3(0.0);
    // The coat's color along `wi` from the coat's frame, in air like the rest of the exit.
    if (!may(MAY_COAT) || (p.flags & BSDF_COAT) == 0)
        return float3(1.0);
    float c = abs(dot((p.flags & BSDF_COAT_FRAME) != 0 ? p.coat_normal : n, wi));
    return coat_passage(p.coat_color, max(p.coat_ior, MIN_IOR), p.coat_weight, max(c, MIN_COS));
}

// `p` with its subsurface share shaded as diffuse reflection in the subsurface color, the
// limit of a vanishing mean free path. Thin-walled materials are left as they are.
public BsdfParams bsdf_subsurface_diffuse(BsdfParams p)
{
    if ((p.flags & BSDF_THIN_WALLED) != 0)
        return p;
    p.base_color = lerp(p.base_color, p.subsurface_color, p.subsurface_weight);
    p.subsurface_weight = 0.0;
    return p;
}

// What `straight_transmission` reads of a surface's parameters and of a ray along `wi`
// (unit) through it, before the medium around it is known.
public struct StraightSurface
{
    float3 color;            // the transmission color
    float c;                 // `wi` . the unit geometric normal on the material's front side
    float3 specular_color;
    float specular_ior;
    float3 coat_color;
    float specular_weight;
    float coat_weight;       // 0 without a coat
    float coat_ior;
    float share;             // (1 - metalness) x transmission weight
    uint flags;              // BSDF_THIN_WALLED of the surface's
    float film;              // the thin film's weight times its presence, 0 without one
    float film_ior;
    float film_thickness;    // nm
}

public StraightSurface straight_surface(BsdfParams p, float3 n, float3 wi)
{
    StraightSurface r;
    r.color = p.transmission_color;
    r.share = (1.0 - p.metalness) * p.transmission_weight;
    r.c = dot(wi, n);
    r.specular_color = p.specular_color;
    r.specular_ior = p.specular_ior;
    r.coat_color = p.coat_color;
    r.specular_weight = p.specular_weight;
    r.coat_weight = (p.flags & BSDF_COAT) != 0 ? p.coat_weight : 0.0;
    r.coat_ior = p.coat_ior;
    r.flags = p.flags & BSDF_THIN_WALLED;
    r.film = 0.0;
    if (may(MAY_FILM) && (p.flags & (BSDF_THIN_FILM | BSDF_COLLAPSED)) == BSDF_THIN_FILM)
        r.film = p.thin_film_weight * openpbr_thin_film_presence_multiplier(p.thin_film_thickness);
    r.film_ior = p.thin_film_ior;
    r.film_thickness = p.thin_film_thickness;
    return r;
}

// What a surface lets through straight along `wi`, without bending: its transmission share,
// surface tint and coat, times 1 - Fresnel at its interface against the medium of IOR
// `exterior_ior` around it. A thin wall's base passes both its faces and the bounces between
// them, as its `thin_specular` lobe does, while its coat is crossed once. `wi` is the light's direction outside the surface,
// so Fresnel is the exterior side's from either side and light at any angle gets in. With
// `window`, for light from every direction outside, `wi` is its direction on the ray's own side:
// light reaches a point inside only within the critical angle, 0 beyond it, and what reflects
// there makes up the rest. A thin film changes the interface's reflectance, on both faces of a
// thin wall, as it does the transmission lobe's.
public float3 straight_transmission(StraightSurface s, float exterior_ior, bool window = false)
{
    bool thin = (s.flags & BSDF_THIN_WALLED) != 0;
    bool inside = window && s.c > 0.0 && !thin;
    float mu = max(abs(s.c), MIN_COS);
    bool coat = may(MAY_COAT) && s.coat_weight > 0.0;
    // The specular weight moves the base's IOR toward that of what lies over it, as in
    // `base_refraction`.
    float over = thin && coat ? lerp(exterior_ior, max(s.coat_ior, MIN_IOR), s.coat_weight) : exterior_ior;
    float ior = over * openpbr_apply_specular_weight_to_ior(s.specular_ior / over, s.specular_weight);
    float eta = inside ? exterior_ior / ior : ior / exterior_ior;
    float f = openpbr_fresnel(eta, mu);
    float coat_eta = max(s.coat_ior, MIN_IOR) / exterior_ior;
    float coat_f = coat ? openpbr_fresnel(coat_eta, mu) : 0.0;
    // A thin wall's coat lies over its front face alone.
    float front = thin && coat ? front_face_fresnel(f, ior, s.coat_ior, s.coat_weight, s.coat_weight * coat_f, exterior_ior, mu) : f;
    float3 tint = view_tint(s.color, thin, mu, eta);
    float3 t = thin ? window_transmittance(front, f, tint) : (1.0 - f) * tint;
    // The crossed surface's material decides this, not the kernel's, so the lobe classes don't
    // gate it.
    if (may(MAY_FILM) && s.film > 0.0)
    {
        float above = inside ? ior : exterior_ior;
        float below = inside ? exterior_ior : ior;
        float3 filmed = film_reflectance(mu, above, s.film_ior, below, float3(0.0), float3(0.0), true, false, s.film_thickness).dielectric;
        t = lerp(t, thin ? window_transmittance(filmed, filmed, tint) : (1.0 - filmed) * tint, s.film);
    }
    t *= s.share;
    if (coat)
    {
        t *= lerp(float3(1.0), coat_transmittance(s.coat_color, coat_eta, mu) * (1.0 - coat_f), s.coat_weight);
    }
    return max(t, 0.0);
}

// `bsdf_straight_transmission` of `p` along `wi` with `n` the unit geometric normal on the
// material's front side.
public float3 bsdf_straight_transmission(BsdfParams p, float3 n, float3 wi, float exterior_ior = 1.0, bool window = false)
{
    return straight_transmission(straight_surface(p, n, wi), exterior_ior, window);
}

// The base specular lobe's roughness once a coat of weight `coat_weight` above it widens it, by
// OpenPBR's coat "Roughening", and in `coat_roughness` the coat's once the fuzz widens it.
float widened_roughness(BsdfParams p, float coat_weight, float fuzz_weight, out float coat_roughness)
{
    float fuzz_adjust = (p.fuzz_color.x + p.fuzz_color.y + p.fuzz_color.z) / 3.0 * p.fuzz_roughness * 0.005;
    coat_roughness = p.coat_roughness;
    if (fuzz_weight != 0.0)
        coat_roughness = lerp(p.coat_roughness,
            fourth_root(min(1.0, sq(sq(p.coat_roughness)) + fuzz_adjust * sq(sq(p.fuzz_roughness)))), fuzz_weight);
    if (coat_weight == 0.0)
        return p.specular_roughness;
    return lerp(p.specular_roughness,
        fourth_root(min(1.0, sq(sq(p.specular_roughness)) + 2.0 * sq(sq(coat_roughness)))), coat_weight);
}

// The anisotropy of the specular lobe of `p`, 0 in a scene without any.
float specular_anisotropy(BsdfParams p)
{
    return may(MAY_ANISOTROPY) && (p.flags & BSDF_ANISOTROPY) != 0 ? p.specular_anisotropy : 0.0;
}

// The GGX alphas of a lobe of alpha `alpha`, as OpenPBR stretches it by `anisotropy`.
float2 lobe_alpha(float alpha, float anisotropy)
{
    if (!may(MAY_ANISOTROPY))
        return float2(max(alpha, MIN_ALPHA));
    return openpbr_compute_anisotropic_alpha(alpha, anisotropy, false, MIN_ALPHA);
}

// The roughness of the smoothest of the lobes of `p` that reflect, along the way it is smoothest.
public float smoothest_lobe(BsdfParams p)
{
    bool coated = (p.flags & BSDF_COAT) != 0 && p.coat_weight > 0.0;
    float2 alpha = lobe_alpha(sq(p.specular_roughness), specular_anisotropy(p));
    float roughness = sqrt(min(alpha.x, alpha.y));
    return coated ? min(roughness, p.coat_roughness) : roughness;
}

// Whether a thin wall of `p` is an ideal mirror and window: what `Bsdf.mirror` gives it, so a ray
// through it keeps its direction exactly.
public bool bsdf_thin_mirror(BsdfParams p)
{
    float coat_weight = (p.flags & BSDF_COAT) != 0 ? p.coat_weight : 0.0;
    float fuzz_weight = (p.flags & BSDF_FUZZ) != 0 ? p.fuzz_weight : 0.0;
    float anisotropy = specular_anisotropy(p);
    float coat_roughness;
    float roughness = widened_roughness(p, coat_weight, fuzz_weight, coat_roughness);
    float2 alpha = lobe_alpha(sq(roughness), anisotropy);
    return max(alpha.x, alpha.y) < MIRROR_ALPHA;
}

// A way in through the surface of a transmitting dielectric of GGX `alpha` along its frame's x and
// y, whose medium is `ior` times the IOR outside, for light from outside along `s`, in that frame,
// whose z is the surface's normal out of the medium: light refracted in through a normal visible
// from `s`, or for a share `even` of the draws, evenly over the hemisphere below, where the
// multiple scattering's transmission reaches too. Its density goes in `pdf`; `u` holds three
// uniform numbers.
public float3 rough_way_in(float2 a, float ior, float3 s, float3 u, float even, out float pdf)
{
    float3 r = u.z < even ? mirrored(sample_uniform_hemisphere(u.xy)) : refract(-s, openpbr_sample_aniso_ggx_smith_vndf(a, s, u.xy), 1.0 / ior);
    // The normal that refracts `s` into `r` lies along `s + ior r`, on the side of `s`.
    float3 h = normalize(s + ior * r);
    if (h.z < 0.0)
        h = -h;
    float sh = dot(s, h);
    float rh = dot(r, h);
    float visible = 0.0;
    if (sh > 0.0 && rh < 0.0)
        visible = openpbr_eval_aniso_smith_g1(s, a) * sh * openpbr_eval_aniso_ggx(h, a) / s.z * sq(ior) * -rh / sq(sh + ior * rh);
    pdf = even * INV_TWO_PI + (1.0 - even) * visible;
    return r;
}

// Prepares `p` at shading normal `n` and geometric normal `ng` (unit, on one side), seen along
// `wo` (unit, toward the viewer), with `exterior_ior` the medium on the side `n` points to. A view
// within 1e-4 of the surface plane leans up to it. Refraction scales radiance by the squared ratio
// of the two IORs, so a path traced from the camera and leaving through another surface cancels the
// scale. A path carrying flux from a light is `adjoint`: its refraction keeps flux unscaled. At one
// wavelength, `dispersion` is its `dispersion_factor` and `exterior_ior` the medium's IOR there.
public Bsdf bsdf_prepare(BsdfParams p, float3 n, float3 ng, float3 wo, float exterior_ior = 1.0, bool adjoint = false, float dispersion = 1.0)
{
    BsdfLayers layers;
    Bsdf s = prepare_layers(p, n, ng, wo, exterior_ior, adjoint, layers, shaded_lobes(), dispersion);
    s.finish(layers, fit_constants());
    return s;
}

// `bsdf_prepare` up to the fitted coefficients: `Bsdf.finish` with `layers` completes it.
public Bsdf bsdf_prepare_layers(BsdfParams p, float3 n, float3 ng, float3 wo, float exterior_ior, bool adjoint, out BsdfLayers layers)
{
    return prepare_layers(p, n, ng, wo, exterior_ior, adjoint, layers, shaded_lobes(), 1.0);
}

// Whether light may pass the surfaces a pipeline shades.
public bool light_passes()
{
    return class_has(CLASS_TRANSMISSION | CLASS_THIN | CLASS_SUBSURFACE);
}

// The lobes (CLASS_*) the surfaces a pipeline shades may have: its class's that the scene has too
// (`may`).
uint shaded_lobes()
{
    uint lobes = BSDF_CLASS & (CLASS_TRANSMISSION | CLASS_THIN);
    if (class_has(CLASS_COAT) && may(MAY_COAT))
        lobes |= CLASS_COAT;
    if (class_has(CLASS_FUZZ) && may(MAY_FUZZ))
        lobes |= CLASS_FUZZ;
    if (class_has(CLASS_FILM) && may(MAY_FILM))
        lobes |= CLASS_FILM;
    if (class_has(CLASS_SUBSURFACE) && may(MAY_SUBSURFACE))
        lobes |= CLASS_SUBSURFACE;
    return lobes;
}

// Whether a surface a pipeline shades may draw lobe `i` of `Bsdf.probability`.
bool lobe_may(uint i)
{
    switch (i)
    {
    case COAT:
        return class_has(CLASS_COAT) && may(MAY_COAT);
    case FUZZ:
        return class_has(CLASS_FUZZ) && may(MAY_FUZZ);
    case WALK:
        return class_has(CLASS_TRANSMISSION | CLASS_SUBSURFACE) && may(MAY_SUBSURFACE);
    case DIELECTRIC_MS:
        return light_passes();
    case THIN_SPECULAR:
    case THIN_DIFFUSE:
        return class_has(CLASS_THIN);
    default:
        return true;
    }
}

// What the coat and fuzz of a surface of `p` pass of its emission toward `wo`
// (`Bsdf.emission_layer`), for a surface other than the vertex a pipeline shades: every lobe
// `p` has counts, whichever the pipeline's own vertices may have.
public float3 bsdf_emission_layer(BsdfParams p, float3 n, float3 ng, float3 wo, float exterior_ior)
{
    BsdfLayers layers;
    return prepare_layers(p, n, ng, wo, exterior_ior, false, layers, CLASS_EVERY, 1.0).emission_layer();
}

// How far specular weight `weight` leaves an IOR of `eta` times the medium's from the medium's,
// over how far it was (`openpbr_apply_specular_weight_to_ior`).
float specular_weight_share(float eta, float weight)
{
    float e = (eta - 1.0) / (eta + 1.0);
    float scale = sqrt(weight);
    return scale * (1.0 - e) / (1.0 - clamp(e * scale, -LARGEST_BELOW_ONE, LARGEST_BELOW_ONE));
}

// How the base of a surface of `p`, seen from inside the interior it bounds where `inside`, in a
// medium of IOR `exterior_ior` with coat and fuzz weights `coat_weight` and `fuzz_weight` and
// anisotropy `anisotropy`, refracts: its IOR ratios (`Bsdf.eta_refraction`, `eta_transparent`,
// `eta_opaque`), the coat's over the medium, its roughness widened by the coat and fuzz as alphas
// and whether it is an ideal mirror. The specular weight moves the base IOR toward the medium
// above it, and what `dispersion`, as `bsdf_prepare` takes it, adds to the IOR with it: a weight of
// 0 hides the base at every wavelength.
public struct BaseRefraction
{
    float eta_refraction;
    float eta_transparent;
    float eta_opaque;
    float coat_eta;
    float specular_ior;
    float coat_ior;
    float roughness;
    float coat_roughness;
    float alpha_iso;
    float2 alpha;
    bool mirror;
}

BaseRefraction base_refraction(BsdfParams p, bool inside, float exterior_ior, float coat_weight, float fuzz_weight, float anisotropy, float dispersion)
{
    BaseRefraction b;
    bool enter_coat = coat_weight > 0.0 && !inside;
    float coat_layer_ior = max(p.coat_ior, MIN_IOR);
    float coat_ior = enter_coat ? lerp(exterior_ior, coat_layer_ior, coat_weight) : exterior_ior;
    float specular_ior = coat_ior * openpbr_apply_specular_weight_to_ior(p.specular_ior / coat_ior, p.specular_weight);
    if (may(MAY_DISPERSION))
        specular_ior += specular_weight_share(p.specular_ior / coat_ior, p.specular_weight) * (dispersed(p.specular_ior, dispersion) - p.specular_ior);
    float eta_r;
    float eta_t;
    float eta_o;
    float coat_eta = 1.0;
    if (inside)
    {
        eta_r = exterior_ior / specular_ior;
        eta_t = eta_r;
        eta_o = specular_ior / exterior_ior;
    }
    else
    {
        eta_r = specular_ior / exterior_ior;
        eta_t = eta_r;
        if (enter_coat)
        {
            // No total internal reflection at the base under a coat that does not bend light.
            eta_t = coat_ior > specular_ior && specular_ior >= exterior_ior ? coat_ior / specular_ior : specular_ior / coat_ior;
            coat_eta = coat_layer_ior / exterior_ior;
        }
        eta_o = eta_t;
    }
    b.eta_refraction = eta_r >= 1.0 ? max(eta_r, 1.0001) : min(eta_r, 1.0 / 1.0001);
    b.eta_transparent = eta_t;
    b.eta_opaque = eta_o;
    b.coat_eta = coat_eta;
    b.specular_ior = specular_ior;
    b.coat_ior = coat_ior;
    b.roughness = widened_roughness(p, coat_weight, fuzz_weight, b.coat_roughness);
    b.alpha_iso = sq(b.roughness);
    b.alpha = lobe_alpha(b.alpha_iso, anisotropy);
    b.mirror = max(b.alpha.x, b.alpha.y) < MIRROR_ALPHA;
    return b;
}

// `base_refraction` of a surface of `p` seen along `wo` about its shading normal `n` as
// `bsdf_prepare` takes it, with the coat and fuzz a pipeline's surfaces may have.
public BaseRefraction bsdf_base_refraction(BsdfParams p, float3 n, float3 wo, float exterior_ior)
{
    bool coat = class_has(CLASS_COAT) && may(MAY_COAT);
    bool fuzz = class_has(CLASS_FUZZ) && may(MAY_FUZZ);
    bool thin = (p.flags & BSDF_THIN_WALLED) != 0;
    float coat_weight = coat && (p.flags & BSDF_COAT) != 0 ? p.coat_weight : 0.0;
    float fuzz_weight = fuzz && (p.flags & BSDF_FUZZ) != 0 ? p.fuzz_weight : 0.0;
    float anisotropy = specular_anisotropy(p);
    return base_refraction(p, dot(wo, n) < 0.0 && !thin, exterior_ior, coat_weight, fuzz_weight, anisotropy, 1.0);
}

// `bsdf_prepare_layers` of a surface that has no lobe but `lobes` (CLASS_*).
Bsdf prepare_layers(BsdfParams p, float3 n, float3 ng, float3 wo, float exterior_ior, bool adjoint, out BsdfLayers layers, uint lobes, float dispersion)
{
    // `finish` sets the rest of it.
    Bsdf s = {};
    // What `lobes` rules out is a constant, never a product with a weight of 0: safe math keeps
    // `x * 0.0`, and the registers of every value made from one.
    bool coat = (lobes & CLASS_COAT) != 0;
    bool fuzz = (lobes & CLASS_FUZZ) != 0;
    bool film = (lobes & CLASS_FILM) != 0;
    // A thin wall's subsurface is diffuse transmission, which its class holds.
    bool subsurface = (lobes & CLASS_SUBSURFACE) != 0 || ((lobes & CLASS_THIN) != 0 && may(MAY_SUBSURFACE));
    bool transmits = (lobes & (CLASS_TRANSMISSION | CLASS_THIN)) != 0;
    // Light may bend into an interior, rather than pass a thin wall straight.
    bool refracts = (lobes & (CLASS_TRANSMISSION | CLASS_SUBSURFACE)) != 0;
    bool passes = transmits || refracts;
    bool thin = (lobes & CLASS_THIN) != 0 && (p.flags & BSDF_THIN_WALLED) != 0;
    bool collapsed = (coat || fuzz) && (p.flags & BSDF_COLLAPSED) != 0;
    float coat_weight = coat && (p.flags & BSDF_COAT) != 0 ? p.coat_weight : 0.0;
    float fuzz_weight = fuzz && (p.flags & BSDF_FUZZ) != 0 ? p.fuzz_weight : 0.0;
    float film_weight = film && (p.flags & BSDF_THIN_FILM) != 0 ? p.thin_film_weight : 0.0;
    if (!subsurface)
        p.subsurface_weight = 0.0;
    if (!transmits)
        p.transmission_weight = 0.0;
    float anisotropy = specular_anisotropy(p);

    bool back = dot(wo, n) < 0.0;
    // With no lobe but the base's reflection, a surface looks the same from either side.
    s.inside = lobes != 0 && back && !thin;
    s.n = back ? -n : n;
    float3 t0, b0;
    orthonormal_basis(n, t0, b0);
    s.t = t0;
    if (may(MAY_ANISOTROPY))
        s.t = cos(p.tangent_angle) * t0 + sin(p.tangent_angle) * b0;
    // Glass keeps its shading normal, about which its refraction and the manifold walks bend light,
    // and so loses the reflections that go below the surface.
    bool refracted = (1.0 - p.metalness) * p.transmission_weight > 0.0;
    bool raised = !refracted && !back && raise_frame(s.n, s.t, ng, wo);
    float3 b = cross(s.n, s.t);
    s.body = raised ? to_local(n, s.t, b, s.n) : float3(0.0, 0.0, 1.0);
    float3 v = to_local(wo, s.t, b, s.n);
    v = leaned(v);
    s.v = v;
    float mu = v.z;
    s.coat_v = v;
    s.fuzz_v = v;
    s.coat_basis = float3x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    s.fuzz_basis = s.coat_basis;
    s.own_frames = coat_weight > 0.0 && (p.flags & BSDF_COAT_FRAME) != 0;
    if (s.own_frames)
    {
        float3 cn = dot(wo, p.coat_normal) < 0.0 ? -p.coat_normal : p.coat_normal;
        float3 ct0, cb0;
        orthonormal_basis(p.coat_normal, ct0, cb0);
        float3 ct = ct0;
        if (may(MAY_ANISOTROPY))
            ct = cos(p.coat_tangent_angle) * ct0 + sin(p.coat_tangent_angle) * cb0;
        raise_frame(cn, ct, ng, wo);
        float3 cb = cross(cn, ct);
        s.coat_basis = float3x3(to_local(ct, s.t, b, s.n), to_local(cb, s.t, b, s.n), to_local(cn, s.t, b, s.n));
        s.coat_v = leaned(mul(s.coat_basis, v));
        // The reference's fuzz lies between the base and the coat.
        float3 fn = safe_normalize(lerp(float3(0.0, 0.0, 1.0), s.coat_basis[2], coat_weight), float3(0.0, 0.0, 1.0));
        float3 ft, fb;
        orthonormal_basis(fn, ft, fb);
        s.fuzz_basis = float3x3(ft, fb, fn);
        s.fuzz_v = leaned(mul(s.fuzz_basis, v));
    }

    BaseRefraction base = base_refraction(p, s.inside, exterior_ior, coat_weight, fuzz_weight, anisotropy, dispersion);
    float eta_r = base.eta_refraction;
    float eta_t = base.eta_transparent;
    float coat_eta = base.coat_eta;
    float eta_o = base.eta_opaque;
    float specular_ior = base.specular_ior;
    float coat_ior = base.coat_ior;
    s.eta_refraction = eta_r;
    s.radiance_scale = adjoint || thin ? 1.0 : 1.0 / (eta_r * eta_r);
    s.eta_transparent = eta_t;
    s.eta_opaque = eta_o;

    float roughness = base.roughness;
    float coat_roughness = base.coat_roughness;
    s.alpha_iso = base.alpha_iso;
    s.alpha = base.alpha;
    s.mirror = base.mirror;
    float coat_alpha = max(sq(coat_roughness), MIN_ALPHA);
    s.coat_alpha = lobe_alpha(coat_alpha, p.coat_anisotropy);
    s.coat_mirror = max(s.coat_alpha.x, s.coat_alpha.y) < MIRROR_ALPHA;
    s.coat_eta = coat_eta;

    // The base: metal over transmission over subsurface over opaque dielectric.
    float dielectric = 1.0 - p.metalness;
    float opaque = (1.0 - p.transmission_weight) * (1.0 - p.subsurface_weight) * dielectric;
    float trans = transmits ? dielectric * p.transmission_weight : 0.0;
    float sss = subsurface ? (1.0 - p.transmission_weight) * dielectric * p.subsurface_weight : 0.0;
    // OpenPBR takes the metal's weight in 0..1; only the dielectric's goes past it.
    float metal_weight = saturate(p.specular_weight);
    float darkened_metal = p.metalness * metal_weight;
    float3 edge = p.specular_color;

    // Coat darkening from internal reflections, as OpenPBR's coat "Darkening" section recommends:
    // K blends the view's Fresnel and the internal diffuse reflection by a base roughness
    // estimate from the unwidened specular roughness, and E_b is the base's albedo at normal
    // incidence, each dielectric slab's interface over its body (a transmissive slab's body is
    // its transmission color, as in Cycles). F_s takes the spec's IOR ratio for a partial coat,
    // lerp(n_b / n_a, n_b / n_c, C), its second ratio inverted under a denser coat ("Total internal
    // reflection"), where the specular lobe divides by the blended IOR.
    float3 darkening = float3(1.0);
    float darkening_presence = coat ? coat_weight * p.coat_darkening : 0.0;
    if (!s.inside && darkening_presence > 0.0)
    {
        float k_smooth = openpbr_fresnel(coat_eta, s.coat_v.z);
        float k_rough = 1.0 - (1.0 - fresnel_albedo(coat_eta)) / sq(coat_eta);
        float n_b = max(may(MAY_DISPERSION) ? dispersed(p.specular_ior, dispersion) : p.specular_ior, MIN_IOR);
        float eta_bc = n_b / max(p.coat_ior, MIN_IOR);
        float eta_s = lerp(n_b / exterior_ior, max(eta_bc, 1.0 / eta_bc), coat_weight);
        float f_s = saturate(p.specular_weight * openpbr_f0_from_ior(eta_s));
        float k = lerp(k_smooth, k_rough, lerp(lerp(1.0, p.specular_roughness, f_s), p.specular_roughness, p.metalness));
        float3 bodies = opaque * p.base_color + sss * p.subsurface_color + trans * p.transmission_color;
        float3 base_albedo = darkened_metal * p.base_color + dielectric * f_s * p.specular_color + (1.0 - f_s) * bodies;
        // A base that reflects everything loses nothing, even where the coat reflects everything
        // back to it (K = 1, past the critical angle of a coat below the medium's IOR).
        float3 delta = select(base_albedo >= 1.0, float3(1.0), (1.0 - k) / (1.0 - base_albedo * k));
        darkening = lerp(float3(1.0), delta, darkening_presence);
    }

    // The coat and fuzz seen from the view.
    s.coat_tint = p.coat_color;
    s.coat_tint_presence = coat_weight;
    float coat_presence = s.inside ? 0.0 : coat_weight;
    float coat_reflected = coat_presence > 0.0 ? coat_presence * dielectric_energy(coat_eta, coat_alpha, s.coat_alpha, s.coat_v) : 0.0;
    float3 coat_in = s.passage(s.coat_v.z) * (1.0 - coat_reflected);
    float fuzz_presence = s.inside ? 0.0 : fuzz_weight;
    s.fuzz_tint = p.fuzz_color;
    s.fuzz_ltc = float3(0.0);
    if (fuzz_presence != 0.0)
        s.fuzz_ltc = ltc_coeffs(p.fuzz_roughness, s.fuzz_v.z);
    float fuzz_in = 1.0 - fuzz_presence * s.fuzz_ltc.z;
    s.layer = s.inside ? float3(1.0) : coat_in * darkening * fuzz_in;
    s.emitted_layer = s.inside ? float3(0.0) : coat_in * fuzz_in;

    // Specular reflection and transmission.
    float3 specular_tint = p.specular_color;
    s.reflect_transparent = !passes ? float3(0.0) : s.inside ? float3(trans + sss) : specular_tint * (thin ? sss : trans + sss);
    s.reflect_opaque = specular_tint * opaque;
    float3 passage = view_tint(p.transmission_color, thin, mu, eta_r);
    float3 tinted = transmits ? trans * passage : float3(0.0);
    bool walk_on = refracts && !s.inside && !thin && sss > 0.0;
    s.transmit = !refracts || thin ? float3(0.0) : tinted + (walk_on ? 0.0 : sss);
    s.sheet = thin && trans > 0.0;
    s.glass = thin ? trans : !refracts ? 0.0 : walk_on ? trans : trans + sss;
    s.walk = float3(walk_on ? sss : 0.0);
    s.walk_apart = false;
    s.bounded = all(s.transmit == 0.0);
    s.metal = darkened_metal;
    s.f0 = p.base_color;
    s.f82 = edge;
    s.film = film_weight > 0.0 ? film_weight * openpbr_thin_film_presence_multiplier(p.thin_film_thickness) : 0.0;
    s.film_thickness = p.thin_film_thickness;
    s.film_exterior = s.inside ? specular_ior : coat_ior;
    s.film_interior = s.inside ? coat_ior : specular_ior;
    s.film_ior = p.thin_film_ior;

    // Thin walls: a window's reflection and transmission, and subsurface as diffuse.
    s.reflect_const = float3(0.0);
    s.thin_specular = float3(0.0);
    s.thin_diffuse = float3(0.0);
    float3 thin_reflect_diffuse = float3(0.0);
    if (thin)
    {
        // The front face lies under the coat and the back one against the exterior.
        float rear = openpbr_fresnel(eta_r, mu);
        float front = may(MAY_COAT) ? front_face_fresnel(rear, specular_ior, p.coat_ior, coat_weight, coat_reflected, exterior_ior, mu) : rear;
        float3 window_r = window_reflectance(front, rear, passage, p.specular_color);
        float3 window_t = window_transmittance(front, rear, passage);
        // A film on the sheet changes both faces' reflectance. It neither absorbs nor scatters,
        // so it reflects the same from either side (Stokes' relations), and the back face's is
        // the front's. Both filmed faces count as the base against the exterior, under a coat too.
        if (class_has(CLASS_FILM) && may(MAY_FILM) && s.film > 0.0)
        {
            float3 filmed = film_reflectance(mu, exterior_ior, s.film_ior, specular_ior, float3(0.0), float3(0.0), true, false, s.film_thickness).dielectric;
            window_r = lerp(window_r, window_reflectance(filmed, filmed, passage, p.specular_color), s.film);
            window_t = lerp(window_t, window_transmittance(filmed, filmed, passage), s.film);
        }
        s.reflect_const = trans * window_r;
        s.thin_specular = trans * window_t;
        float forward = (p.subsurface_anisotropy + 1.0) * 0.5;
        float3 albedo = sss * p.subsurface_color;
        s.thin_diffuse = albedo * forward;
        thin_reflect_diffuse = albedo * (1.0 - forward);
    }

    // Energy lost to multiple scattering between microfacets, returned as wide lobes, but for a
    // share of what a solid interface that light passes reflects, which its reflection lobe takes.
    s.dms_ec = 0.0;
    s.dms_ratio = 0.5;
    layers.mms_ec = 0.0;
    layers.mms_average = 1.0;
    s.dms_average_above = 1.0;
    s.dms_average_below = 1.0;
    s.g1v = openpbr_eval_aniso_smith_g1(s.v, s.alpha);
    // A thin wall's two lobes, 0 without one. Its subsurface is diffuse under the specular layer,
    // which takes the complement of its whole albedo (OpenPBR's thin-walled subsurface), so no lobe
    // returns its scattering between microfacets again.
    s.dms_reflect = s.reflect_const;
    s.dms_transmit = s.thin_specular;
    if (refracts && !thin)
    {
        s.dms_reflect = s.reflect_transparent;
        s.dms_transmit = s.transmit;
    }
    float metal_ec = metal_energy_complement(s.alpha_iso, s.alpha, v);
    float e_ss = 1.0 - metal_ec;
    if (s.alpha_iso >= MIN_MS_ALPHA)
    {
        if (s.sheet)
        {
            // The window's two coefficients hold the split already, which `dielectric_ms` takes too.
            s.dms_ratio = reflect_probability(s.dms_reflect, s.dms_transmit);
            s.dms_reflect /= max(s.dms_ratio, F32_MIN_NORMAL);
            s.dms_transmit /= max(1.0 - s.dms_ratio, F32_MIN_NORMAL);
            s.dms_ec = metal_ec;
            s.dms_average_above = openpbr_clamp_average_energy_complement_above_zero(openpbr_look_up_ideal_metal_average_energy_complement(s.alpha_iso));
            s.dms_average_below = s.dms_average_above;
        }
        // Each of these multiplies the base's transmitting or walking share.
        else if (refracts && (walk_on || any(s.dms_reflect != 0.0) || any(s.dms_transmit != 0.0)))
        {
            float lost = openpbr_look_up_ideal_dielectric_energy_complement(eta_r, dielectric_loss_alpha(s.alpha_iso, s.alpha, v, eta_r), mu);
            float reflected = dielectric_ms_reflected(eta_r, s.alpha_iso, mu);
            // Past the critical angle the walk mostly leaves about the mirror direction; where
            // facets pass light it leaves wide. The reflection lobe's white albedo is `e_ss`.
            float along = reflected * openpbr_fresnel(eta_r, mu);
            s.reflect_const = s.dms_reflect * (lost * along / e_ss);
            s.dms_ec = lost * (1.0 - along);
            s.dms_ratio = (reflected - along) / (1.0 - along);
            s.dms_average_above = openpbr_clamp_average_energy_complement_above_zero(openpbr_look_up_ideal_dielectric_average_energy_complement(eta_r, s.alpha_iso));
            if (walk_on || any(s.dms_transmit > 0.0))
                s.dms_average_below = openpbr_clamp_average_energy_complement_above_zero(openpbr_look_up_ideal_dielectric_average_energy_complement(1.0 / eta_r, s.alpha_iso));
        }
        layers.mms_ec = metal_ec;
        if (s.metal > 0.0)
            layers.mms_average = openpbr_clamp_average_energy_complement_above_zero(openpbr_look_up_ideal_metal_average_energy_complement(s.alpha_iso));
    }

    // Diffuse under the specular layer, scaled by the layer's albedo complement at the view
    // alone: OpenPBR's non-reciprocal albedo scaling.
    s.diffuse_roughness = p.diffuse_roughness;
    s.diffuse = p.base_color * opaque + thin_reflect_diffuse;
    float diffuse_ec = 1.0;
    bool layered = opaque > 0.0 || (thin && sss > 0.0);
    if (layered)
        diffuse_ec = opaque_dielectric_energy_complement(eta_o, s.alpha_iso, s.alpha, v, metal_ec);
    // The table's complement is the plain dielectric's, but a film changes how much the specular
    // layer reflects, and OpenPBR's white furnace holds with a film: the film only moves energy
    // between the specular layer and the base. So the diffuse lobes get back what the film takes
    // from the specular albedo at the view, or give up what it adds, integrated over the visible
    // normals with the plain dielectric's on the same points so that their errors cancel. Single
    // scattering's albedo is F G1(l) over the visible normals, as G2 = G1(v) G1(l). The factor
    // stays beside the albedo rather than in it, as EON is not linear in its albedo.
    float3 complement = float3(diffuse_ec);
    float3 single = float3(1.0 - diffuse_ec);
    if (class_has(CLASS_FILM) && may(MAY_FILM) && s.film > 0.0 && layered)
    {
        float plain = 0.0;
        float3 filmed = float3(0.0);
        // The points start at the azimuth of the view stretched by the roughness. Isotropic visible
        // normals are symmetric about the plane through it and the normal, so there they cover the
        // half circle on one side; anisotropic ones are not, and take twice the points over the
        // whole circle.
        float2 stretched = s.alpha * v.xy;
        float start = any(stretched != 0.0) ? atan2(stretched.y, stretched.x) * (0.5 * INV_PI) : 0.0;
        uint points = s.mirror ? 1 : s.alpha.x == s.alpha.y ? FILM_POINTS : 2 * FILM_POINTS;
        for (uint i = 0; i < points; i++)
        {
            float3 h = float3(0.0, 0.0, 1.0);
            if (!s.mirror)
            {
                // Hammersley points, centered in their strata.
                float2 u = float2(start + (float(i) + 0.5) / float(2 * FILM_POINTS),
                    float(reversebits(i)) * 0x1p-32 + 0.5 / float(points));
                h = openpbr_sample_aniso_ggx_smith_vndf(s.alpha, v, u);
            }
            float c = saturate(dot(v, h));
            float3 l = 2.0 * c * h - v;
            float w = l.z > 0.0 ? (s.mirror ? 1.0 : openpbr_eval_aniso_smith_g1(l, s.alpha)) : 0.0;
            if (w > 0.0)
            {
                plain += w * openpbr_fresnel(eta_o, c);
                filmed += w * film_reflectance(
                    c, s.film_exterior, s.film_ior, s.film_interior, s.f0, s.f82, true, false,
                    s.film_thickness).dielectric;
            }
        }
        complement -= s.film * (filmed - plain) / float(points);
        single = lerp(float3(plain), filmed, s.film) / float(points);
    }
    float3 rc;
    float3 metallic;
    float3 tc;
    s.coefficients(mu, rc, metallic, tc);
    // What the interface returns after more than one microfacet belongs to its reflection lobe,
    // not to the base. The complement stays a share of the light, which the errors of the fit and
    // the quadrature can carry past 0 or 1.
    if (layered && s.alpha_iso >= MIN_MS_ALPHA)
    {
        float per_e_ss = 1.0 / e_ss;
        float3 average = saturate(single * per_e_ss);
        float3 multiple = opaque_dielectric_ms(average, metal_ec, mu);
        complement -= average * multiple;
        multiple *= per_e_ss;
        // The estimates below take the Fresnel factor at the view, which at a grazing one is far
        // above the average this light met.
        rc += (s.reflect_opaque + (thin ? s.reflect_transparent : 0.0)) * average * multiple;
        s.reflect_opaque *= 1.0 + multiple;
        if (thin)
            s.reflect_transparent *= 1.0 + multiple;
    }
    s.diffuse_comp = saturate(complement);

    // Directional albedo estimates without the coat and fuzz: `finish` adds them, folded or
    // not, and turns the estimates into lobe probabilities.
    float3 below = s.layer * s.leaving(v);
    s.coat_presence = collapsed ? 0.0 : coat_presence * fuzz_in;
    s.fuzz_presence = collapsed ? 0.0 : fuzz_presence;
    layers.collapsed = collapsed;
    layers.e_ss = e_ss;
    layers.coat_roughness = coat_roughness;
    layers.e[COAT] = float3(coat_reflected * fuzz_in);
    layers.e[FUZZ] = fuzz ? fuzz_presence * s.fuzz_ltc.z * p.fuzz_color : float3(0.0);
    layers.e[SPECULAR] = rc * e_ss * below;
    layers.e[WALK] = float3(0.0);
    layers.e[DIELECTRIC_MS] = float3(0.0);
    layers.e[METAL_MS] = float3(0.0);
    layers.metal_below = darkened_metal * below;
    layers.metal_weight = metal_weight;
    layers.e[DIFFUSE] = s.diffuse * s.diffuse_comp * below;
    layers.e[THIN_SPECULAR] = float3(0.0);
    layers.e[THIN_DIFFUSE] = float3(0.0);
    layers.specular_single = rc * below;
    layers.metal_single = metallic * below;
    layers.specular_multiple = float3(0.0);
    layers.estimate.specular = float3(0.0);
    layers.estimate.transmission = float3(0.0);
    s.walk_ms_share = 0.0;
    if (thin)
    {
        layers.e[THIN_SPECULAR] = s.thin_specular * e_ss * below;
        layers.e[THIN_DIFFUSE] = s.thin_diffuse * s.diffuse_comp * below;
    }
    if (passes)
    {
        // The specular layer's and the scattering between microfacets' share that passes the
        // surface.
        float3 passed = refracts ? s.transmit * tc : float3(0.0);
        float3 passed_ms = s.dms_transmit * (1.0 - s.dms_ratio) * s.dms_ec;
        float3 reflected_ms = s.dms_reflect * s.dms_ratio * s.dms_ec;
        layers.e[SPECULAR] = (rc + passed) * e_ss * below;
        layers.e[DIELECTRIC_MS] = (reflected_ms + passed_ms) * below;
        layers.specular_multiple = reflected_ms * below;
        layers.estimate.transmission = (passed * e_ss + passed_ms) * below + layers.e[THIN_SPECULAR];
    }
    if (refracts && subsurface)
    {
        float3 walk_ss = s.walk * tc * e_ss;
        float walk_ms = s.walk.x * (1.0 - s.dms_ratio) * s.dms_ec;
        layers.e[WALK] = (walk_ss + walk_ms) * below;
        if (walk_ms > 0.0)
            s.walk_ms_share = min(walk_ms / (max_component(walk_ss) + walk_ms), 1.0);
    }
    layers.estimate.diffuse = layers.e[DIFFUSE] + layers.e[THIN_DIFFUSE];
    layers.estimate.subsurface = layers.e[WALK];
    layers.glossy_bias = lerp(SPECULAR_BIAS, 1.0, roughness);
    layers.coat_bias = lerp(SPECULAR_BIAS, 1.0, coat_roughness);
    layers.dms_floor = s.dms_ec > 0.0 && (any(s.dms_reflect > 0.0) || any(s.dms_transmit > 0.0));
    layers.mms_floor = layers.mms_ec > 0.0 && s.metal > 0.0;
    return s;
}
