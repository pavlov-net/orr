//! The atmosphere area's probe kernels against orr_atmosphere's shader root, and orr's kernels
//! with `AtmosphereSky` linked as the environment and `AtmosphereMedium` as the medium.

use std::path::Path;

use orr_shaders::build::{Build, Error, LinkPoint};

pub(crate) fn build(dir: &Path, out: &Path) -> Result<(), Error> {
    let sky = "orr_atmosphere.atmosphere";
    Build::new()?
        .kernels(dir.join("kernels"))
        .prefix("atmosphere")
        .out_dir(out)
        .dep("orr_atmosphere")
        .compile()?;
    Build::new()?
        .dep("orr_atmosphere")
        .out_dir(out.join("linked"))
        .link(LinkPoint::Environment, "sky", sky, "AtmosphereSky")
        .link(LinkPoint::Medium, "air", sky, "AtmosphereMedium")
        .compile()?;
    Ok(())
}
