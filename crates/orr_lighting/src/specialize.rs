//! The masks path pipelines and the masked support kernels are made for (`specialize.slang`): what
//! their paths may meet, `path_may` and its bits in the low word and `scene_may.slang`'s
//! `path_may2`, what a scene's surface evaluations and hits may meet, in the high one.

use orr_scene::SceneFeatures;

use crate::shaders::specialize;

/// The specialization constant id of `path_may`.
pub(crate) const PATH_MAY_ID: u32 = 110;
pub(crate) const MAY_FIRST_LIGHTS: u64 = specialize::MAY_FIRST_LIGHTS as u64;
pub(crate) const MAY_DISPERSION: u64 = specialize::MAY_DISPERSION as u64;
pub(crate) const MAY_CAUSTICS: u64 = specialize::MAY_CAUSTICS as u64;
pub(crate) const MAY_VIEW: u64 = specialize::MAY_VIEW as u64;
pub(crate) const MAY_BACKGROUND: u64 = specialize::MAY_BACKGROUND as u64;
pub(crate) const MAY_UPDATE: u64 = specialize::MAY_UPDATE as u64;
pub(crate) const MAY_PHOTON: u64 = specialize::MAY_PHOTON as u64;
pub(crate) const MAY_DEBUG: u64 = specialize::MAY_DEBUG as u64;
pub(crate) const MAY_REFERENCE: u64 = specialize::MAY_REFERENCE as u64;
pub(crate) const MAY_FROST: u64 = specialize::MAY_FROST as u64;
pub(crate) const MAY_WALK: u64 = specialize::MAY_WALK as u64;
pub(crate) const MAY_LOCAL: u64 = specialize::MAY_LOCAL as u64;
pub(crate) const MAY_TRACED: u64 = specialize::MAY_TRACED as u64;
pub(crate) const MAY_EMITTER: u64 = specialize::MAY_EMITTER as u64;
pub(crate) const MAY_FROXELS: u64 = specialize::MAY_FROXELS as u64;
pub(crate) const MAY_CACHE: u64 = specialize::MAY_CACHE as u64;
pub(crate) const MAY_COAT: u64 = specialize::MAY_COAT as u64;
pub(crate) const MAY_FUZZ: u64 = specialize::MAY_FUZZ as u64;
pub(crate) const MAY_FILM: u64 = specialize::MAY_FILM as u64;
pub(crate) const MAY_SUBSURFACE: u64 = specialize::MAY_SUBSURFACE as u64;
/// The lobes a plain surface lacks.
pub(crate) const MAY_LOBES: u64 = specialize::MAY_LOBES as u64;
pub(crate) const MAY_INTERIORS: u64 = specialize::MAY_INTERIORS as u64;
pub(crate) const MAY_LAYERS: u64 = specialize::MAY_LAYERS as u64;
pub(crate) const MAY_COVERAGE: u64 = specialize::MAY_COVERAGE as u64;
pub(crate) const MAY_PARTICLES: u64 = specialize::MAY_PARTICLES as u64;
pub(crate) const MAY_LOCAL_LIGHTS: u64 = specialize::MAY_LOCAL_LIGHTS as u64;
pub(crate) const MAY_DIRECTIONAL: u64 = specialize::MAY_DIRECTIONAL as u64;
pub(crate) const MAY_EMISSIVE: u64 = specialize::MAY_EMISSIVE as u64;
pub(crate) const MAY_GO_ON: u64 = specialize::MAY_GO_ON as u64;
pub(crate) const MAY_PROXIES: u64 = specialize::MAY_PROXIES as u64;
pub(crate) const MAY_SMOKE: u64 = specialize::MAY_SMOKE as u64;
pub(crate) const MAY_SCATTERING: u64 = specialize::MAY_SCATTERING as u64;
pub(crate) const MAY_MEDIUM: u64 = specialize::MAY_MEDIUM as u64;
/// The bit of `path_may2`, in the high word, that says a directional, sphere, point or rect light
/// may reach a point through the surface of solid glass, which the path tracer's manifold
/// next-event estimation takes (`MAY2_MANIFOLDS`).
pub(crate) fn may_manifolds() -> u64 {
    u64::from(!SceneFeatures(!SceneFeatures::INTERIORS.0).surface_may()) << 32
}
/// The bit of `path_may2`, in the high word, that a view's sparse paths decide
/// (`MAY2_SPARSE_PATHS`), which no scene feature does.
pub(crate) const MAY_SPARSE_PATHS: u64 = (orr_scene::path_may2::MAY2_SPARSE_PATHS as u64) << 32;
/// What a pipeline runs the paths of.
pub(crate) const MAY_SOURCES: u64 = MAY_VIEW | MAY_BACKGROUND | MAY_UPDATE | MAY_PHOTON;
/// Whether the first vertices of paths that may meet `may` run in a launch of their own
/// (`splits_first`).
pub(crate) fn splits_first(may: u64) -> bool {
    const WHOLE: u64 = specialize::MAY_WHOLE as u64;
    // A raygen tests the mask of its source alone.
    const { assert!(WHOLE & MAY_SOURCES == 0) };
    cfg!(target_vendor = "apple") && may & WHOLE == 0
}
/// Whether the bounces of a view's paths that may meet `may` run in launches of their own, which
/// keep nothing of a path but its slot's words: no layer or medium it left last, no walk of
/// its shadow ray or of its own and no snapshot for its companions.
pub(crate) fn splits_bounce(may: u64) -> bool {
    let whole = MAY_LAYERS | MAY_INTERIORS | MAY_SCATTERING | MAY_DISPERSION | may_manifolds();
    splits_first(may) && may & MAY_VIEW != 0 && may & whole == 0
}
/// The bit of `path_may2`, in the high word, that `feature` decides.
pub(crate) fn may2(feature: SceneFeatures) -> u64 {
    u64::from(!SceneFeatures(!feature.0).surface_may()) << 32
}
/// Everything: what a pipeline made without a value may meet.
pub(crate) const MAY_ALL: u64 = u64::MAX;
