//! The scene area's kernels against orr_scene's shader root, `hot/`, which the hot reload
//! test edits a copy of, and orr_scene's and the area's kernels with the
//! surfaces of `surfaces/` linked: the parallax card as surface 1, the context probe as 2, the
//! steady surface as 3, the producer words as 4, the finest pick as 5, the ripple, cliffs and lifted displacements as
//! 1, 2 and 3, and the drawn blades' geometry as drawn 1.

use std::path::Path;

use orr_shaders::build::{Build, Error, LinkPoint};

pub(crate) fn build(dir: &Path, out: &Path) -> Result<(), Error> {
    let kernels = dir.join("kernels");
    let own_points = Build::new()
        .kernels(&kernels)
        .prefix("scene")
        .out_dir(out)
        .dep("orr_scene")
        .compile()?
        .link_points;

    Build::new()
        .kernels(dir.join("hot"))
        .prefix("scene_hot")
        .out_dir(out.join("hot"))
        .compile()?;

    Build::new()
        .dep("orr_scene")
        .include_as("scene", &kernels)
        .include(dir.join("surfaces"))
        .link_points(&own_points.display().to_string())
        .out_dir(out.join("linked"))
        .link(LinkPoint::Surface, "parallax", "parallax", "Parallax")
        .link(LinkPoint::Surface, "probe", "probe", "Probe")
        .link(LinkPoint::Surface, "steady", "steady", "Steady")
        .link(LinkPoint::Surface, "words", "words", "Words")
        .link(LinkPoint::Surface, "finest", "finest", "Finest")
        .link(LinkPoint::Displacement, "ripple", "ripple", "Ripple")
        .link(LinkPoint::Displacement, "cliffs", "cliffs", "Cliffs")
        .link(LinkPoint::Displacement, "lifted", "lifted", "Lifted")
        .link(LinkPoint::Drawn, "blades", "drawn_blades", "DrawnBlades")
        .compile()?;
    Ok(())
}
