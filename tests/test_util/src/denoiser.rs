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

/// The weights `ORR_DENOISER` asks for, the full network's without it: the file `OIDN_WEIGHTS`
/// names, as Bazel sets it, or the pruned network's beside it. `None` where it is not set.
pub fn oidn_weights() -> Option<Vec<u8>> {
    let mut path = env::var("OIDN_WEIGHTS").ok().filter(|p| !p.is_empty())?;
    if env::var("ORR_DENOISER").is_ok_and(|d| d == "oidn-pruned") {
        let full = path.strip_suffix("_mvzb_i8.tza");
        let full =
            full.unwrap_or_else(|| panic!("OIDN_WEIGHTS {path}: no pruned network beside it"));
        path = format!("{full}_mvzb_game_i8.tza");
    }
    Some(std::fs::read(&path).unwrap_or_else(|e| panic!("OIDN_WEIGHTS {path}: {e}")))
}
