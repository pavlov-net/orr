//! The stock writer of the poses of copies whose joints sway in the wind
//! ([`SceneCompute::sway`](crate::SceneCompute::sway)).

use orr_gpu::GpuPtr;
use orr_math::{DVec3, UVec2, Vec2};

use crate::InstanceRange;
use crate::raster::GRID_X;
use crate::shaders::wind::{WindBend, WindRoot};

/// The air over a rectangle of the ground, a velocity per cell.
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
    /// The most transforms in a pose block of the copies' models ([`Scenes::pose_block`]).
    ///
    /// [`Scenes::pose_block`]: crate::Scenes::pose_block
    pub parts: u32,
    /// The prevailing wind, world x and z: the air's velocity without `field`, and the breeze the
    /// plants bend to on top of the air, 0.15 of it, as NVIDIA's forest sample adds its ambient
    /// breeze.
    pub wind: Vec2,
    /// The air by place: each copy takes the cell under its origin, clamped to the edge.
    pub field: Option<WindField>,
    /// The plants' bend per cell of `field`, or one without, which follows the air with inertia
    /// and sways the copies; its effect is half its largest at a speed of 2 and grows toward the
    /// largest past that, and a strong gust's peak brings pixel chains' copies nearer. Kept from
    /// frame to frame by [`SceneCompute::sway`]: all zero before its first frame, it starts
    /// settled. Read and written until the frame completes, and the same in every call of a frame
    /// that shares it.
    ///
    /// [`SceneCompute::sway`]: crate::SceneCompute::sway
    pub bend: GpuPtr<WindBend>,
}

impl Wind {
    /// The cells of [`Self::bend`].
    pub fn bend_cells(&self) -> u64 {
        live_field(self).map_or(1, |f| u64::from(f.size.x) * u64::from(f.size.y))
    }
}

fn live_field(wind: &Wind) -> Option<WindField> {
    wind.field.filter(|f| f.size.x > 0 && f.size.y > 0)
}

/// The kernels' root for `wind` at time `time` s, which measures copies through `views`, in the
/// frame of the scene's first focus `origin`, and the sway's grid of workgroups and the bend's.
pub(crate) fn root(
    scene: GpuPtr<crate::shaders::types::SceneRoot>,
    (views, view_count): (GpuPtr<crate::shaders::types::SeenView>, u32),
    wind: &Wind,
    time: f64,
    origin: DVec3,
) -> (WindRoot, [u32; 3], [u32; 3]) {
    let field = live_field(wind);
    let corner = field.map_or(DVec3::ZERO, |f| f.corner - origin);
    let threads = u64::from(wind.copies.count) * u64::from(wind.parts);
    let groups = threads.div_ceil(64) as u32;
    let root = WindRoot {
        scene,
        field: field.map_or(GpuPtr::NULL, |f| f.cells.cast()),
        views,
        bend: wind.bend,
        first: wind.copies.first,
        count: wind.copies.count,
        parts: wind.parts,
        view_count,
        size_x: field.map_or(1, |f| f.size.x),
        size_z: field.map_or(1, |f| f.size.y),
        cell: field.map_or(1.0, |f| f.cell),
        // The kernel's waves repeat every 1000 s.
        time: time.rem_euclid(1000.0) as f32,
        wind: [wind.wind.x, wind.wind.y, corner.x as f32, corner.z as f32],
    };
    let grid = |groups: u32| [groups.min(GRID_X), groups.div_ceil(GRID_X), 1];
    let cells = wind.bend_cells().div_ceil(64) as u32;
    (root, grid(groups), grid(cells))
}
