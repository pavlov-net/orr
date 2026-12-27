//! The air over the terrain, which steep ground slows.

use orr::gpu::{Allocation, Device, MemoryKind};
use orr::math::{DVec3, UVec2, Vec2};
use orr::scene::{WindBend, WindField};
use rayon::prelude::*;

use crate::ground::Ground;

/// m: the edge of a cell of the field.
const CELL: f64 = 25.0;
/// Points along a cell's edge at which its air is measured.
const POINTS: usize = 4;

/// The velocities a wind settles at over the terrain and the bend of the plants there.
pub(crate) struct Air {
    corner: DVec3,
    side: u32,
    cells: Allocation<[f32; 2]>,
    bend: Allocation<WindBend>,
}

impl Air {
    /// The air of `wind`, m/s along x and z, over `ground`, a square of `size` m centered on the
    /// origin.
    pub(crate) fn new(gpu: &Device, ground: &Ground, size: f64, wind: Vec2) -> Self {
        let side = (size / CELL).ceil() as usize;
        let corner = DVec3::new(-0.5 * size, 0.0, -0.5 * size);
        let count = (side * side) as u64;
        let mut cells = gpu
            .gpu_malloc::<[f32; 2]>(MemoryKind::Upload, count, "forest air")
            .expect("forest air");
        let velocities = cells.as_mut_slice().expect("mapped");
        velocities.par_iter_mut().enumerate().for_each(|(i, v)| {
            let at = |cell: usize, point: usize| {
                (cell as f64 + (point as f64 + 0.5) / POINTS as f64) * CELL - 0.5 * size
            };
            let shares = (0..POINTS * POINTS).map(|p| {
                let normal = ground.normal(at(i % side, p % POINTS), at(i / side, p / POINTS));
                let rise = -Vec2::new(normal.x as f32, normal.z as f32) / normal.y as f32;
                settled(rise, wind.normalize_or_zero())
            });
            *v = (wind * shares.sum::<f32>() / (POINTS * POINTS) as f32).to_array();
        });
        let mut bend = gpu
            .gpu_malloc::<WindBend>(MemoryKind::Upload, count, "forest bend")
            .expect("forest bend");
        bend.as_mut_slice()
            .expect("mapped")
            .fill(bytemuck::Zeroable::zeroed());
        Self {
            corner,
            side: side as u32,
            cells,
            bend,
        }
    }

    pub(crate) fn field(&self) -> WindField {
        WindField {
            cells: self.cells.gpu(),
            size: UVec2::splat(self.side),
            corner: self.corner,
            cell: CELL as f32,
        }
    }

    pub(crate) fn bend(&self) -> &Allocation<WindBend> {
        &self.bend
    }
}

/// The share of a wind toward `toward` that is left over ground which rises by `rise` along x and
/// z: where the sample's solver (`wind_update.comp.glsl`) comes to rest at 60 frames a second,
/// without the turns it gives the wind. Each frame it takes some of the air's speed by the ground's
/// roughness, twice, and by its climb, keeps half of the frame before's and lets the wind pull at
/// the air.
fn settled(rise: Vec2, toward: Vec2) -> f32 {
    // Its roughness is how far the heights two cells of 3 m apart differ.
    let rough = 1.0 - (0.02 * 6.0 * rise.abs().element_sum()).min(0.1);
    let climb = (1.0 - 0.15 * rise.dot(toward).max(0.0)).max(0.7);
    let kept = 0.5 + 0.5 * 0.9995 * rough * rough * climb;
    let pull = 1.0 - (-1.0 / 60.0f32).exp();
    pull / (1.0 - (1.0 - pull) * kept)
}
