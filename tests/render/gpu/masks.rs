//! Whether the quick scenes reach every kernel feature: the union of the path pipeline masks
//! their views ask for, in both modes, holds every `path_may` and `path_may2` bit not exempted
//! here with a reason. A bit no scene sets is code no quick run tests.

use orr::orr_lighting::path_may;
use orr::orr_scene::path_may2;
use tests::render::run::Outcome;
use tests::render::scene::Scene;

pub(crate) const NAME: &str = "path_masks_cover_the_kernels";

/// `path_may`'s bits in the low word and `path_may2`'s in the high one, each with why the quick
/// scenes need not set it, if they need not.
macro_rules! bits {
    ($($module:ident :: $bit:ident $(=> $why:literal)?),* $(,)?) => {
        &[$((
            stringify!($bit),
            ($module::$bit as u64) << bits!(@word $module),
            bits!(@why $($why)?),
        )),*]
    };
    (@word path_may) => { 0 };
    (@word path_may2) => { 32 };
    (@why) => { None };
    (@why $why:literal) => { Some($why) };
}

#[allow(clippy::type_complexity)]
const BITS: &[(&str, u64, Option<&str>)] = bits![
    path_may::MAY_BACKGROUND => "background paths serve real-time depth of field, which has no gate yet",
    path_may::MAY_CACHE,
    path_may::MAY_CAUSTICS,
    path_may::MAY_COAT,
    path_may::MAY_COVERAGE,
    path_may::MAY_DEBUG => "the harness renders no debug view",
    path_may::MAY_DIRECTIONAL,
    path_may::MAY_DISPERSION => "no quick scene disperses",
    path_may::MAY_EMISSIVE => "no quick scene has an emissive surface",
    path_may::MAY_EMITTER => "no quick scene has an emissive surface",
    path_may::MAY_FILM,
    path_may::MAY_FROST => "frosted glass needs reconstruction, which the harness turns off",
    path_may::MAY_FROXELS,
    path_may::MAY_FUZZ,
    path_may::MAY_INTERIORS,
    path_may::MAY_LAYERS,
    path_may::MAY_LOCAL,
    path_may::MAY_LOCAL_LIGHTS,
    path_may::MAY_MEDIUM => "only a medium the consumer links sets it",
    path_may::MAY_PARTICLES => "particles are the consumer's, not the stage's",
    path_may::MAY_PHOTON,
    path_may::MAY_PROXIES => "no quick scene has a medium",
    path_may::MAY_REFERENCE,
    path_may::MAY_SCATTERING => "no quick scene has a medium",
    path_may::MAY_SMOKE => "no quick scene has a medium",
    path_may::MAY_SUBSURFACE => "no quick scene has subsurface",
    path_may::MAY_TRACED => "the harness rasterizes real time's primary hits",
    path_may::MAY_UPDATE,
    path_may::MAY_VIEW,
    path_may::MAY_WALK => "no quick scene has subsurface or a scattering interior",
    path_may2::MAY2_VERTEX_COLORS => "no quick scene has vertex colors",
    path_may2::MAY2_TILES => "no quick scene has textures",
    path_may2::MAY2_STREAMS => "no quick scene has textures",
    path_may2::MAY2_DECALS => "no quick scene has a decal",
    path_may2::MAY2_PRODUCERS => "producers are the consumer's, not the stage's",
    path_may2::MAY2_STRANDS => "producers are the consumer's, not the stage's",
    path_may2::MAY2_SKINNING => "the harness places no posed content",
    path_may2::MAY2_COATED_EMITTERS => "no quick scene has an emissive surface",
    path_may2::MAY2_THIN_DIELECTRICS,
    path_may2::MAY2_NEURAL_TEXTURES => "no quick scene has textures",
    path_may2::MAY2_LINKED => "linked surface types are the consumer's",
    path_may2::MAY2_EMISSION_FACTORS => "no quick scene has an emissive surface",
    path_may2::MAY2_LINKED_EMISSION_FACTORS => "linked surface types are the consumer's",
    path_may2::MAY2_LOBE_FACTORS,
    path_may2::MAY2_LINKED_LOBE_FACTORS => "linked surface types are the consumer's",
    path_may2::MAY2_LINKED_TRANSMISSION_FACTORS => "linked surface types are the consumer's",
    path_may2::MAY2_UNSHADOWED_LIGHTS => "no quick scene turns a light's shadows off",
    path_may2::MAY2_SHAPED_LIGHTS => "no quick scene shapes a light",
    path_may2::MAY2_MANIFOLDS,
    path_may2::MAY2_DOMES,
];

/// Fails when the union of `masks`, each quick scene's, misses a bit that isn't exempt; not
/// assessed when there are no quick scenes or one has no mask.
pub(crate) fn check(quick: &[&Scene], masks: &[(String, u64)]) -> Outcome {
    if quick.is_empty() {
        return Outcome::Ignored("the playlist has no quick scenes".into());
    }
    let missing: Vec<String> = quick
        .iter()
        .map(|s| s.name())
        .filter(|n| !masks.iter().any(|(m, _)| m == n))
        .collect();
    if !missing.is_empty() {
        return Outcome::Ignored(format!("no mask from {}", missing.join(", ")));
    }
    let union = masks.iter().fold(0, |u, (_, m)| u | m);
    let uncovered: Vec<&str> = BITS
        .iter()
        .filter(|(_, bit, why)| why.is_none() && union & bit == 0)
        .map(|(name, ..)| *name)
        .collect();
    if uncovered.is_empty() {
        Outcome::Ok
    } else {
        Outcome::Failed(format!("no quick scene sets {}", uncovered.join(", ")))
    }
}
