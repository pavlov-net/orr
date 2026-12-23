//! Builds the suite's probe kernels against orr_clouds's shader root, and orr's kernels
//! with `CloudySky` linked as the environment and `CloudyAir` as the medium.

use std::env;
use std::path::PathBuf;

use orr_shaders::build::{Build, LinkPoint};

fn main() {
    let dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let clouds = "orr_clouds.clouds";
    let result = Build::new()
        .and_then(|b| {
            b.kernels(dir.join("src"))
                .dep("orr_atmosphere")
                .dep("orr_clouds")
                .compile()
        })
        .and_then(|_| {
            Build::new()?
                .dep("orr_atmosphere")
                .dep("orr_clouds")
                .out_dir(out.join("linked"))
                .link(LinkPoint::Environment, "clouds", clouds, "CloudySky")
                .link(LinkPoint::Medium, "clouds", clouds, "CloudyAir")
                .compile()
        });
    if let Err(e) = result {
        panic!("{e}");
    }
}
