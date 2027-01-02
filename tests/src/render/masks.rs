//! Whether the quick scenes reach every kernel feature: the union of the path pipeline masks
//! their views ask for, in real time, holds every `path_may`, `path_may2`, `path_may3` and
//! `stage_may` bit not exempted here with a reason, and none that is: an exemption that a scene
//! makes untrue goes, so that the scene is held to the bit. A bit no scene sets is code no quick run
//! tests.

use orr::lighting::path_may;
use orr::scene::{path_may2, path_may3, stage_may};

use super::run::Outcome;
use super::scene::Scene;

pub const NAME: &str = "path_masks_cover_the_kernels";

/// One kernel gate bit: its constant name, its position in a mask (`orr::lighting::PathsRan`), and
/// why the quick scenes need not set it, if they need not.
#[derive(Clone, Copy, Debug)]
pub struct GateBit {
    pub name: &'static str,
    pub mask: u128,
    pub exempt: Option<&'static str>,
    /// Whether a quick scene sets an exempt bit on some devices.
    pub by_device: bool,
}

/// Each word's bits, with why the quick scenes need not set one, if they need not: after
/// `by_device`, why only some devices set it.
macro_rules! bits {
    ($($module:ident :: $bit:ident $(=> $($by_device:ident)? $why:literal)?),* $(,)?) => {
        &[$(GateBit {
            name: stringify!($bit),
            mask: ($module::$bit as u128) << bits!(@word $module),
            exempt: bits!(@why $($why)?),
            by_device: bits!(@by_device $($($by_device)?)?),
        }),*]
    };
    (@word path_may) => { 0 };
    (@word path_may2) => { 32 };
    (@word path_may3) => { 64 };
    (@word stage_may) => { 96 };
    (@why) => { None };
    (@why $why:literal) => { Some($why) };
    (@by_device) => { false };
    (@by_device by_device) => { true };
}

pub const BITS: &[GateBit] = bits![
    path_may::MAY_ANISOTROPY,
    path_may::MAY_BACKGROUND => "no renderer view traces the layer behind its depth of field",
    path_may::MAY_CACHE,
    path_may::MAY_CAUSTICS,
    path_may::MAY_COAT,
    path_may::MAY_COVERAGE,
    path_may::MAY_DEBUG => "the harness renders no debug view",
    path_may::MAY_DIRECTIONAL,
    path_may::MAY_DISPERSION,
    path_may::MAY_EMISSIVE,
    path_may::MAY_FIRST_LIGHTS => "the harness reuses no lights",
    path_may::MAY_EMITTER => "only the emitter stage's own pipeline sets it, never a view's mask",
    path_may::MAY_FILM,
    path_may::MAY_FROST => "frosted glass needs reconstruction, which the harness turns off",
    path_may::MAY_FROXELS,
    path_may::MAY_FUZZ,
    path_may::MAY_GO_ON => "only a pipeline's own hit stages set it, never a view's mask",
    path_may::MAY_INTERIORS,
    path_may::MAY_LAYERS,
    path_may::MAY_LOCAL,
    path_may::MAY_LOCAL_LIGHTS,
    path_may::MAY_MEDIUM => "only a medium the consumer links sets it",
    path_may::MAY_PARTICLES => "particles are the consumer's, not the stage's",
    path_may::MAY_PHOTON,
    path_may::MAY_PROXIES => "no quick scene has a medium",
    path_may::MAY_REFERENCE => "quick runs render real time alone",
    path_may::MAY_SCATTERING,
    path_may::MAY_SMOKE => "no quick scene has a medium",
    path_may::MAY_SUBSURFACE,
    path_may::MAY_UPDATE,
    path_may::MAY_VIEW,
    path_may::MAY_WALK,
    path_may2::MAY2_VERTEX_COLORS,
    path_may2::MAY2_TILES => "no quick scene's textures cook as tiles",
    path_may2::MAY2_STREAMS,
    path_may2::MAY2_DECALS => "no quick scene has a decal",
    path_may2::MAY2_MORE_TEXTURES,
    path_may2::MAY2_PRODUCERS,
    path_may2::MAY2_STRANDS,
    path_may2::MAY2_SKINNING,
    path_may2::MAY2_COATED_EMITTERS,
    path_may2::MAY2_THIN_DIELECTRICS,
    path_may2::MAY2_NEURAL_TEXTURES,
    path_may2::MAY2_LINKED => "linked surface types are the consumer's",
    path_may2::MAY2_HAIR,
    path_may2::MAY2_SPLATS => "splats are the consumer's, not the stage's",
    path_may2::MAY2_PICKS => "linked surface types are the consumer's",
    path_may2::MAY2_PICKED_LIGHT => "linked surface types are the consumer's",
    path_may2::MAY2_PICKING_GLASS => "linked surface types are the consumer's",
    path_may2::MAY2_UNSHADOWED_LIGHTS,
    path_may2::MAY2_SHAPED_LIGHTS,
    path_may2::MAY2_MANIFOLDS,
    path_may2::MAY2_DOMES,
    path_may2::MAY2_POINTS => "producers are the consumer's, not the stage's",
    path_may2::MAY2_EXTENDED,
    path_may2::MAY2_MEDIUM_TEXTURES => "no quick scene textures an interior medium",
    path_may2::MAY2_OBJECT_NORMALS,
    path_may2::MAY2_SURFACE_TEXTURES,
    path_may2::MAY2_STRAND_TUBES => by_device "strands trace as tubes only without linear swept spheres",
    path_may2::MAY2_CARDS => "no quick scene cooks foliage",
    path_may2::MAY2_PIXEL_CHAINS => "no quick scene sets a pixel chain",
    path_may2::MAY2_ELEMENTS => "no quick scene cooks foliage",
    path_may2::MAY2_ZONES => "no quick scene has copies with runs or ones a kernel places",
    path_may2::MAY2_SPARSE_PATHS => "the harness renders every pixel's full path",
    path_may3::MAY3_MEDIUM_LAYER => "only a linked medium with a layer sets it",
    path_may3::MAY3_PRIORITIES => "no quick scene has solids that overlap",
    path_may3::MAY3_SECOND_UVS,
    path_may3::MAY3_LEARNED_LIGHT => "the harness renders every pixel's full path",
    stage_may::MAY_EMISSION_FACTORS,
    stage_may::MAY_LINKED_EMISSION_FACTORS => "linked surface types are the consumer's",
    stage_may::MAY_LOBE_FACTORS,
    stage_may::MAY_LINKED_LOBE_FACTORS => "linked surface types are the consumer's",
    stage_may::MAY_LINKED_TRANSMISSION_FACTORS => "linked surface types are the consumer's",
    stage_may::MAY_EMISSIVE_DECALS => "no quick scene has a decal",
];

/// Names of every bit set in `mask`, in [`BITS`] order.
pub fn bit_names(mask: u128) -> Vec<&'static str> {
    BITS.iter()
        .filter(|b| mask & b.mask != 0)
        .map(|b| b.name)
        .collect()
}

/// Fails when the union of `masks`, each quick scene's, misses a bit that isn't exempt, or holds one
/// that is on every device; not assessed when there are no quick scenes or one has no mask.
pub fn check(quick: &[&Scene], masks: &[(String, u128)]) -> Outcome {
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
    let named = |wrong: &dyn Fn(&GateBit) -> bool| {
        let names: Vec<&str> = BITS.iter().filter(|b| wrong(b)).map(|b| b.name).collect();
        names.join(", ")
    };
    let set = |b: &GateBit| union & b.mask != 0;
    let uncovered = named(&|b| b.exempt.is_none() && !set(b));
    let reached = named(&|b| b.exempt.is_some() && !b.by_device && set(b));
    let mut wrong = Vec::new();
    if !uncovered.is_empty() {
        wrong.push(format!("no quick scene sets {uncovered}"));
    }
    if !reached.is_empty() {
        wrong.push(format!(
            "a quick scene sets {reached}, so the exemption in {} is untrue",
            file!()
        ));
    }
    if wrong.is_empty() {
        Outcome::Ok
    } else {
        Outcome::Failed(wrong.join("; "))
    }
}
