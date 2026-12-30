//! The masks path pipelines and the masked support kernels are made for (`specialize.slang`): what
//! their paths may meet, in words of 32 bits: `path_may`, the lowest, `scene_may.slang`'s
//! `path_may2` and `path_may3`, what a scene's surface evaluations and hits may meet, and
//! [`stage_may`](orr_scene::stage_may), which no shader reads.

use orr_scene::SceneFeatures;

use crate::shaders::specialize;

/// The specialization constant id of `path_may`.
pub(crate) const PATH_MAY_ID: u32 = 110;
pub(crate) const MAY_FIRST_LIGHTS: u128 = specialize::MAY_FIRST_LIGHTS as u128;
pub(crate) const MAY_DISPERSION: u128 = specialize::MAY_DISPERSION as u128;
pub(crate) const MAY_CAUSTICS: u128 = specialize::MAY_CAUSTICS as u128;
pub(crate) const MAY_VIEW: u128 = specialize::MAY_VIEW as u128;
pub(crate) const MAY_BACKGROUND: u128 = specialize::MAY_BACKGROUND as u128;
pub(crate) const MAY_UPDATE: u128 = specialize::MAY_UPDATE as u128;
pub(crate) const MAY_PHOTON: u128 = specialize::MAY_PHOTON as u128;
pub(crate) const MAY_DEBUG: u128 = specialize::MAY_DEBUG as u128;
pub(crate) const MAY_REFERENCE: u128 = specialize::MAY_REFERENCE as u128;
pub(crate) const MAY_FROST: u128 = specialize::MAY_FROST as u128;
pub(crate) const MAY_WALK: u128 = specialize::MAY_WALK as u128;
pub(crate) const MAY_LOCAL: u128 = specialize::MAY_LOCAL as u128;
pub(crate) const MAY_EMITTER: u128 = specialize::MAY_EMITTER as u128;
pub(crate) const MAY_FROXELS: u128 = specialize::MAY_FROXELS as u128;
pub(crate) const MAY_CACHE: u128 = specialize::MAY_CACHE as u128;
pub(crate) const MAY_COAT: u128 = specialize::MAY_COAT as u128;
pub(crate) const MAY_FUZZ: u128 = specialize::MAY_FUZZ as u128;
pub(crate) const MAY_FILM: u128 = specialize::MAY_FILM as u128;
pub(crate) const MAY_SUBSURFACE: u128 = specialize::MAY_SUBSURFACE as u128;
pub(crate) const MAY_ANISOTROPY: u128 = specialize::MAY_ANISOTROPY as u128;
/// The lobes a plain surface lacks.
pub(crate) const MAY_LOBES: u128 = specialize::MAY_LOBES as u128;
pub(crate) const MAY_INTERIORS: u128 = specialize::MAY_INTERIORS as u128;
pub(crate) const MAY_LAYERS: u128 = specialize::MAY_LAYERS as u128;
pub(crate) const MAY_COVERAGE: u128 = specialize::MAY_COVERAGE as u128;
pub(crate) const MAY_PARTICLES: u128 = specialize::MAY_PARTICLES as u128;
pub(crate) const MAY_LOCAL_LIGHTS: u128 = specialize::MAY_LOCAL_LIGHTS as u128;
pub(crate) const MAY_DIRECTIONAL: u128 = specialize::MAY_DIRECTIONAL as u128;
pub(crate) const MAY_EMISSIVE: u128 = specialize::MAY_EMISSIVE as u128;
pub(crate) const MAY_GO_ON: u128 = specialize::MAY_GO_ON as u128;
pub(crate) const MAY_PROXIES: u128 = specialize::MAY_PROXIES as u128;
pub(crate) const MAY_SMOKE: u128 = specialize::MAY_SMOKE as u128;
pub(crate) const MAY_SCATTERING: u128 = specialize::MAY_SCATTERING as u128;
pub(crate) const MAY_MEDIUM: u128 = specialize::MAY_MEDIUM as u128;
/// The bit of `path_may2` that says a directional, sphere, point or rect light
/// may reach a point through the surface of solid glass, which the path tracer's manifold
/// next-event estimation takes (`MAY2_MANIFOLDS`).
pub(crate) fn may_manifolds() -> u128 {
    scene_bit(SceneFeatures::INTERIORS)
}
/// The bit of `path_may2` that a view's sparse paths decide
/// (`MAY2_SPARSE_PATHS`), which no scene feature does.
pub(crate) const MAY_SPARSE_PATHS: u128 = (orr_scene::path_may2::MAY2_SPARSE_PATHS as u128) << 32;
/// The bit of `path_may3` that a view's learned light decides (`MAY3_LEARNED_LIGHT`), which no
/// scene feature does.
pub(crate) const MAY_LEARNED_LIGHT: u128 = (orr_scene::path_may3::MAY3_LEARNED_LIGHT as u128) << 64;
/// The last word, which no shader reads: what decides which stages a pipeline's hit groups have.
pub(crate) const MAY_STAGES: u128 = (u32::MAX as u128) << 96;
/// What a pipeline runs the paths of.
pub(crate) const MAY_SOURCES: u128 = MAY_VIEW | MAY_BACKGROUND | MAY_UPDATE | MAY_PHOTON;
/// Whether the first vertices of paths that may meet `may` run in a launch of their own
/// (`splits_first`).
pub(crate) fn splits_first(may: u128) -> bool {
    const WHOLE: u128 = specialize::MAY_WHOLE as u128;
    // A raygen tests the mask of its source alone.
    const { assert!(WHOLE & MAY_SOURCES == 0) };
    may & WHOLE == 0
}
/// Whether launches over a list of the paths that go on can run a view's paths that may meet `may`:
/// only Metal's threads can run as another of their launch (`launch_as`).
fn lists_paths(may: u128) -> bool {
    cfg!(target_vendor = "apple") && splits_first(may) && may & MAY_VIEW != 0
}
/// What a path keeps outside its slot's words from one bounce to the next: the layer or medium it
/// left last, a walk of its shadow ray or of its own, or a snapshot for its companions.
fn trailing() -> u128 {
    MAY_LAYERS | MAY_INTERIORS | MAY_SCATTERING | MAY_DISPERSION | may_manifolds()
}
/// Whether the bounces of a view's paths that may meet `may` run in launches of their own, which
/// keep nothing of a path but its slot's words. Only Metal's hits can be kept for a later launch to
/// invoke (`keep_traced`).
pub(crate) fn splits_bounce(may: u128) -> bool {
    lists_paths(may) && may & trailing() == 0
}
/// Whether a view's paths that may meet `may`, whose bounces don't run in launches of their own,
/// may be left by their groups of threads for a launch over those that go on (`leaves_paths`).
pub(crate) fn packs_paths(may: u128) -> bool {
    lists_paths(may) && may & trailing() != 0
}
/// The words that a scene which may hold `features` decides alone, every one but the lowest: each
/// bit clear only where the feature is ruled out.
pub(crate) fn scene_words(features: SceneFeatures) -> u128 {
    u128::from(features.surface_may()) << 32 | u128::from(features.stage_may()) << 96
}
/// The bit of those words that `feature` decides.
pub(crate) fn scene_bit(feature: SceneFeatures) -> u128 {
    scene_words(SceneFeatures(u64::MAX)) & !scene_words(SceneFeatures(!feature.0))
}
/// Everything: what a pipeline made without a value may meet.
pub(crate) const MAY_ALL: u128 = u128::MAX;
