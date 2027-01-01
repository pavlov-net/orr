//! Which denoiser a run asks for, and Open Image Denoise's weights.

use std::env;

/// A denoiser a run can ask for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Denoiser {
    /// The platform's: DLSS, or MetalFX on Apple.
    Platform,
    /// Open Image Denoise's, on a device that has the platform's too.
    Oidn,
    /// ANR's, on a device that has the platform's too.
    Anr,
}

/// The denoiser `ORR_DENOISER` asks for: `oidn`, `oidn-pruned` for its smaller network, `anr`, or
/// the platform's where it is not set.
pub fn asked() -> Denoiser {
    match env::var("ORR_DENOISER").as_deref() {
        Ok("oidn" | "oidn-pruned") => Denoiser::Oidn,
        Ok("anr") => Denoiser::Anr,
        Ok("") | Err(_) => Denoiser::Platform,
        Ok(other) => panic!("ORR_DENOISER {other}: expected oidn, oidn-pruned or anr"),
    }
}

/// The weights `ORR_DENOISER` asks for: the file `OIDN_WEIGHTS` names, or `OIDN_PRUNED_WEIGHTS`
/// for `oidn-pruned`, as Bazel sets them. `None` where the variable is not set.
pub fn oidn_weights() -> Option<Vec<u8>> {
    let pruned = env::var("ORR_DENOISER").is_ok_and(|d| d == "oidn-pruned");
    let name = if pruned {
        "OIDN_PRUNED_WEIGHTS"
    } else {
        "OIDN_WEIGHTS"
    };
    let path = env::var(name).ok().filter(|p| !p.is_empty())?;
    Some(std::fs::read(&path).unwrap_or_else(|e| panic!("{name} {path}: {e}")))
}
