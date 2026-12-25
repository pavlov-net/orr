//! Compiles the examples' kernels and the grass example's (`grass/`) against orr's shader roots, with orr's Slang structs mapped
//! to the Rust types orr publishes, and orr's kernels four times: with the planet's sky and
//! medium linked, with the blade field's geometry and surface beside them, and with the ocean's
//! displacement and surface beside them, and once with the clouds' sky and medium in their place.
//! Sets `cfg(dlss)` when orr has DLSS, `cfg(metalfx)` when it has MetalFX, and
//! `cfg(reconstruction)` with either.

use std::env;
use std::path::{Path, PathBuf};

use orr_shaders::build::{Build, Error, LinkPoint, Output};

fn main() {
    println!("cargo::rustc-check-cfg=cfg(dlss)");
    println!("cargo::rustc-check-cfg=cfg(metalfx)");
    println!("cargo::rustc-check-cfg=cfg(reconstruction)");
    let dlss = env::var_os("DEP_ORR_DLSS").is_some();
    // MetalFX needs no SDK at build time: the feature on an Apple target is enough.
    let metalfx = env::var_os("CARGO_FEATURE_METALFX").is_some()
        && env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple");
    if dlss {
        println!("cargo::rustc-cfg=dlss");
    }
    if metalfx {
        println!("cargo::rustc-cfg=metalfx");
    }
    if dlss || metalfx {
        println!("cargo::rustc-cfg=reconstruction");
    }
    let dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let built = Build::new().and_then(|b| b.kernels(dir.join("shaders")).dep("orr").compile());
    let grass = built.and_then(|_| {
        Build::new()?
            .kernels(dir.join("grass"))
            .prefix(GRASS)
            .include_as("orr_examples", dir.join("shaders"))
            .dep("orr")
            .out_dir(out.join("grass"))
            .compile()
    });
    let linked = grass
        .and_then(|_| link_kernels(&dir, false))
        .and_then(|_| link_kernels(&dir, true))
        .and_then(|_| link_ocean(false))
        .and_then(|_| link_ocean(true))
        .and_then(|_| link_clouds());
    if let Err(e) = linked {
        panic!("{e}");
    }
}

/// The name `grass/`'s modules are imported under.
const GRASS: &str = "orr_examples_grass";

/// orr's kernels with `AtmosphereSky` and `AtmosphereMedium` linked, into `linked/`; with
/// `blades`, `BladeGeometry` and `BladeSurface` linked too, into `linked_blades/`.
fn link_kernels(dir: &Path, blades: bool) -> Result<Output, Error> {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let sky = "orr_atmosphere.atmosphere";
    let build = Build::new()?
        .dep("orr_atmosphere")
        .link(LinkPoint::Environment, "sky", sky, "AtmosphereSky")
        .link(LinkPoint::Medium, "air", sky, "AtmosphereMedium");
    if !blades {
        return build.out_dir(out.join("linked")).compile();
    }
    let field = format!("{GRASS}.blade_surface");
    build
        .include_as("orr_examples", dir.join("shaders"))
        .include_as(GRASS, dir.join("grass"))
        .out_dir(out.join("linked_blades"))
        .link(LinkPoint::Drawn, "blades", &field, "BladeGeometry")
        .link(LinkPoint::Surface, "blades", &field, "BladeSurface")
        .compile()
}

/// orr's kernels with `AtmosphereSky`, `AtmosphereMedium`, `OceanDisplacement` and
/// `OceanSurface` linked, into `linked_ocean/`; with `cloudy`, `CloudySky` and `CloudyAir` in
/// the atmosphere's place, into `linked_planet/`.
fn link_ocean(cloudy: bool) -> Result<Output, Error> {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let ocean = "orr_ocean.ocean";
    let build = Build::new()?.dep("orr_atmosphere").dep("orr_ocean");
    let build = if cloudy {
        let clouds = "orr_clouds.clouds";
        build
            .dep("orr_clouds")
            .out_dir(out.join("linked_planet"))
            .link(LinkPoint::Environment, "clouds", clouds, "CloudySky")
            .link(LinkPoint::Medium, "clouds", clouds, "CloudyAir")
    } else {
        let sky = "orr_atmosphere.atmosphere";
        build
            .out_dir(out.join("linked_ocean"))
            .link(LinkPoint::Environment, "sky", sky, "AtmosphereSky")
            .link(LinkPoint::Medium, "air", sky, "AtmosphereMedium")
    };
    build
        .link(LinkPoint::Displacement, "ocean", ocean, "OceanDisplacement")
        .link(LinkPoint::Surface, "ocean", ocean, "OceanSurface")
        .link(LinkPoint::Surface, "lake", ocean, "OceanSheet")
        .compile()
}

/// orr's kernels with `CloudySky` and `CloudyAir` linked, into `linked_clouds/`.
fn link_clouds() -> Result<Output, Error> {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let clouds = "orr_clouds.clouds";
    Build::new()?
        .dep("orr_atmosphere")
        .dep("orr_clouds")
        .out_dir(out.join("linked_clouds"))
        .link(LinkPoint::Environment, "clouds", clouds, "CloudySky")
        .link(LinkPoint::Medium, "clouds", clouds, "CloudyAir")
        .compile()
}
