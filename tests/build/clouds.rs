//! The clouds area's probe kernels against orr_clouds's shader root, and orr's kernels with
//! `CloudySky` linked as the environment and `CloudyAir` as the medium.

use std::path::Path;

use orr_shaders::build::{Build, Error, LinkPoint};

pub(crate) fn build(dir: &Path, out: &Path) -> Result<(), Error> {
    let clouds = "orr_clouds.clouds";
    Build::new()?
        .kernels(dir.join("kernels"))
        .prefix("clouds")
        .out_dir(out)
        .dep("orr_atmosphere")
        .dep("orr_clouds")
        .compile()?;
    Build::new()?
        .dep("orr_atmosphere")
        .dep("orr_clouds")
        .out_dir(out.join("linked"))
        .link(LinkPoint::Environment, "clouds", clouds, "CloudySky")
        .link(LinkPoint::Medium, "clouds", clouds, "CloudyAir")
        .compile()?;
    Ok(())
}
