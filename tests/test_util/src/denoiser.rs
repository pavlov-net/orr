//! Which denoiser a run asks for, and Open Image Denoise's weights.

use std::env;

/// Whether `ORR_DENOISER` asks for Open Image Denoise on a device that has the platform's denoiser
/// too: `oidn`, or `oidn-pruned` for the smaller network.
pub fn asks_for_oidn() -> bool {
    match env::var("ORR_DENOISER").as_deref() {
        Ok("oidn" | "oidn-pruned") => true,
        Ok("") | Err(_) => false,
        Ok(other) => panic!("ORR_DENOISER {other}: expected oidn or oidn-pruned"),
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
