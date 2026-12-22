//! Builds orr's kernels with `OceanDisplacement` linked as a displacement and `OceanSurface`
//! as a surface, and the suite's own kernels.

use std::env;
use std::path::PathBuf;

use orr_shaders::build::{Build, LinkPoint};

fn main() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let ocean = "orr_ocean.ocean";
    let result = Build::new().and_then(|b| {
        b.dep("orr_ocean")
            .out_dir(out.join("linked"))
            .link(LinkPoint::Displacement, "ocean", ocean, "OceanDisplacement")
            .link(LinkPoint::Surface, "ocean", ocean, "OceanSurface")
            .compile()
    });
    let result = result.and_then(|_| {
        Build::new()?
            .kernels(PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("src"))
            .dep("orr_ocean")
            .out_dir(out.join("kernels"))
            .compile()
    });
    if let Err(e) = result {
        panic!("{e}");
    }
}
