//! Compiles orr's kernels with the planet's sky and medium linked, as the Sponza example has them.

use orr_shaders::build::{Build, LinkPoint};

fn main() {
    let sky = "orr_atmosphere.atmosphere";
    Build::new()
        .dep("orr_atmosphere")
        .link(LinkPoint::Environment, "sky", sky, "AtmosphereSky")
        .link(LinkPoint::Medium, "air", sky, "AtmosphereMedium")
        .out_dir("linked")
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
}
