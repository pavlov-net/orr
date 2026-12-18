//! The stock writer of the poses of copies whose joints sway in the wind
//! ([`SceneCompute::sway`](crate::SceneCompute::sway)).

use orr_gpu::GpuPtr;
use orr_math::{DVec3, UVec2, Vec2};

use crate::InstanceRange;
use crate::shaders::wind::WindRoot;

/// Workgroups per row of the sway dispatch (the row width in `wind.slang`).
pub(crate) const ROW: u32 = 65535;

/// The wind over a rectangle of the ground, a velocity per cell.
#[derive(Clone, Copy, Debug)]
pub struct WindField {
    /// Velocities, world x and z, cell rows along x one after another along z; read until the
    /// frame completes.
    pub cells: GpuPtr<[f32; 2]>,
    /// Cells along x and z, each at least 1.
    pub size: UVec2,
    /// The world position of the corner of cell (0, 0) with the least x and z; its height is
    /// ignored.
    pub corner: DVec3,
    /// The edge of a cell, m.
    pub cell: f32,
}

/// What [`SceneCompute::sway`](crate::SceneCompute::sway) poses the copies of a range by.
#[derive(Clone, Copy, Debug)]
pub struct Wind {
    /// The copies: each with its own pose block, in a pose group written by [`GroupWriter::Gpu`].
    ///
    /// [`GroupWriter::Gpu`]: crate::GroupWriter::Gpu
    pub copies: InstanceRange,
    /// The most parts of a mesh of the copies' models ([`orr_pack::mesh::MeshInfo::parts`]).
    pub parts: u32,
    /// The wind where `field` has none, world x and z. Its effect is half its largest at a speed of
    /// 2 and grows toward the largest past that.
    pub wind: Vec2,
    /// The wind by place, sampled at each copy's origin, bilinearly and clamped to its edge.
    pub field: Option<WindField>,
    /// The budget of a part level, pixels: copies take the coarsest part level whose lost swing
    /// projects within it, as their models' pixel chain's
    /// [`PixelSwitch::motion`](crate::PixelSwitch::motion).
    pub motion_pixels: f32,
}

/// The kernel's root for `wind` at time `time` s, in the frame of the scene's first focus
/// `origin`, and its grid of workgroups.
pub(crate) fn root(
    scene: GpuPtr<crate::shaders::types::SceneRoot>,
    wind: &Wind,
    time: f64,
    origin: DVec3,
) -> (WindRoot, [u32; 3]) {
    let field = wind.field.filter(|f| f.size.x > 0 && f.size.y > 0);
    let corner = field.map_or(DVec3::ZERO, |f| f.corner - origin);
    let threads = u64::from(wind.copies.count) * u64::from(wind.parts);
    let groups = threads.div_ceil(64) as u32;
    let root = WindRoot {
        scene,
        field: field.map_or(GpuPtr::NULL, |f| f.cells.cast()),
        first: wind.copies.first,
        count: wind.copies.count,
        parts: wind.parts,
        _pad0: 0,
        size_x: field.map_or(0, |f| f.size.x),
        size_z: field.map_or(0, |f| f.size.y),
        cell: field.map_or(1.0, |f| f.cell),
        // The kernel's waves repeat every 1000 s.
        time: time.rem_euclid(1000.0) as f32,
        wind: [wind.wind.x, wind.wind.y, corner.x as f32, corner.z as f32],
        motion_pixels: wind.motion_pixels,
        _pad1: 0,
        _pad2: 0,
        _pad3: 0,
    };
    (root, [groups.min(ROW), groups.div_ceil(ROW), 1])
}
