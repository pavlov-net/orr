//! The scene area's kernels against orr_scene's shader root, `hot/` from a copy in the output
//! directory that the hot reload test edits, and orr_scene's and the area's kernels with the
//! surfaces of `surfaces/` linked: the parallax card as surface 1, the context probe as 2, the
//! steady surface as 3, the producer words as 4, the ripple and cliffs displacements as 1 and
//! 2, and the drawn blades' geometry as drawn 1.

use std::fs;
use std::path::Path;

use orr_shaders::build::{Build, Error, LinkPoint};

pub(crate) fn build(dir: &Path, out: &Path) -> Result<(), Error> {
    let kernels = dir.join("kernels");
    let own_points = Build::new()?
        .kernels(&kernels)
        .prefix("scene")
        .out_dir(out)
        .dep("orr_scene")
        .compile()?
        .link_points;

    let hot = out.join("hot-src");
    fs::create_dir_all(&hot).unwrap();
    let src = dir.join("hot/fill.slang");
    println!("cargo::rerun-if-changed={}", src.display());
    let text = fs::read_to_string(&src).unwrap();
    let copy = hot.join("fill.slang");
    // Rewritten only when it differs, so an unchanged copy does not rerun this script.
    if fs::read_to_string(&copy).ok().as_deref() != Some(text.as_str()) {
        fs::write(&copy, text).unwrap();
    }
    Build::new()?
        .kernels(&hot)
        .prefix("scene_hot")
        .out_dir(out.join("hot"))
        .compile()?;

    let surface = |name: &str| dir.join(format!("surfaces/{name}.slang"));
    Build::new()?
        .dep("orr_scene")
        .include_as("scene", &kernels)
        .link_points(&own_points.display().to_string())
        .out_dir(out.join("linked"))
        .link(
            LinkPoint::Surface,
            "parallax",
            surface("parallax"),
            "Parallax",
        )
        .link(LinkPoint::Surface, "probe", surface("probe"), "Probe")
        .link(LinkPoint::Surface, "steady", surface("steady"), "Steady")
        .link(LinkPoint::Surface, "words", surface("words"), "Words")
        .link(
            LinkPoint::Displacement,
            "ripple",
            surface("ripple"),
            "Ripple",
        )
        .link(
            LinkPoint::Displacement,
            "cliffs",
            surface("cliffs"),
            "Cliffs",
        )
        .link(
            LinkPoint::Drawn,
            "blades",
            surface("drawn_blades"),
            "DrawnBlades",
        )
        .compile()?;
    Ok(())
}
