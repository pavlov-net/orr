//! The lighting area's kernels against orr_lighting's shader roots, orr_scene's and
//! orr_lighting's kernels with `surfaces/context.slang` linked as surface 1,
//! `kernels/rings.slang`'s `Rings` as surface 2, `surfaces/stand_in.slang` as surface 3,
//! `surfaces/gray.slang` as surface 4 and `surfaces/ripples.slang` as surface 5, and
//! orr_lighting's with `kernels/media_types.slang`'s `StockFog` linked as the medium.

use std::path::Path;

use orr_shaders::build::{Build, Error, LinkPoint};

pub(crate) fn build(dir: &Path, out: &Path) -> Result<(), Error> {
    let kernels = dir.join("kernels");
    Build::new()
        .kernels(&kernels)
        .prefix("lighting")
        .out_dir(out)
        .dep("orr_lighting")
        .compile()?;
    Build::new()
        .dep("orr_lighting")
        .include(dir.join("surfaces"))
        .include(&kernels)
        .out_dir(out.join("linked"))
        .link(LinkPoint::Surface, "context", "context", "Context")
        .link(LinkPoint::Surface, "rings", "rings", "Rings")
        .link(LinkPoint::Surface, "stand_in", "stand_in", "StandIn")
        .link(LinkPoint::Surface, "gray", "gray", "Gray")
        .link(LinkPoint::Surface, "ripples", "ripples", "Ripples")
        .compile()?;
    Build::new()
        .dep("orr_lighting")
        .include(&kernels)
        .out_dir(out.join("fogged"))
        .link(LinkPoint::Medium, "fog", "media_types", "StockFog")
        .compile()?;
    Ok(())
}
