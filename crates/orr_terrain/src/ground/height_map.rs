//! A square of heights as a smooth surface, the same for the GPU's land and what the CPU puts on it.

use orr::gpu::{
    Allocation, CommandList, ComputePipeline, Device, GpuPtr, Hazards, MemoryKind, ShaderStage,
    SpecData, Stages,
};
use orr_math::{DVec2, IVec2};
use orr_shaders::ShaderModule;

use crate::gpu::HeightMap as HeightMapGpu;
use crate::shaders::ground::height_levels::{self, GROUP};
use crate::{Error, Result};

/// Where the heights of a height map lie: at the middles of the squares that `side` by `side` of them
/// cut `size` m of the world into, by rows along x from the corner with the least x and z.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeightGrid {
    /// m: the corner's x and z in the world.
    pub corner: IVec2,
    /// m along a side.
    pub size: f64,
    /// Heights along a side, a power of two from 4 to 2^14.
    pub side: u32,
}

impl HeightGrid {
    fn check(&self) -> Result<()> {
        if !(self.side.is_power_of_two() && (4..=1 << 14).contains(&self.side)) {
            return Err(Error::Input(
                "a height map has a power of two of heights to a side, from 4 to 2^14",
            ));
        }
        if !(self.size.is_finite() && self.size > 0.0) {
            return Err(Error::Input("a height map's size is above 0"));
        }
        Ok(())
    }

    /// The height in m at the world's (`x`, `z`) and how much it rises per m along x and z, of the
    /// surface that `heights` give: a cubic B-spline over them, level past their edges, which is what
    /// `height_surface` reads of a [`HeightMap`] of them at a step no longer than they are apart.
    ///
    /// # Panics
    ///
    /// If there are not `side` by `side` heights.
    pub fn surface(&self, heights: &[f32], x: f64, z: f64) -> (f64, DVec2) {
        let side = self.side as usize;
        assert_eq!(heights.len(), side * side, "heights of a height map");
        let per_m = f64::from(self.side) / self.size;
        let along = |v: f64, corner: i32| {
            let at = (v - f64::from(corner)) * per_m - 0.5;
            let below = at.floor();
            let t = at - below;
            let s = 1.0 - t;
            let weights = [
                s * s * s,
                4.0 + t * t * (3.0 * t - 6.0),
                4.0 + s * s * (3.0 * s - 6.0),
                t * t * t,
            ];
            let rates = [-s * s, t * (3.0 * t - 4.0), s * (4.0 - 3.0 * s), t * t];
            let places = [-1.0, 0.0, 1.0, 2.0]
                .map(|k| (below + k).clamp(0.0, f64::from(self.side) - 1.0) as usize);
            (places, weights.map(|w| w / 6.0), rates.map(|r| 0.5 * r))
        };
        let (columns, wx, dx) = along(x, self.corner.x);
        let (rows, wz, dz) = along(z, self.corner.y);
        let mut height = 0.0;
        let mut rise = DVec2::ZERO;
        for (j, row) in rows.into_iter().enumerate() {
            let row = columns.map(|i| f64::from(heights[row * side + i]));
            let of = |w: [f64; 4]| (0..4).map(|i| w[i] * row[i]).sum::<f64>();
            height += wz[j] * of(wx);
            rise += DVec2::new(wz[j] * of(dx), dz[j] * of(wx));
        }
        (height, rise * per_m)
    }
}

/// Heights on the GPU for a land to read by `height_surface` of `orr_terrain`'s Slang API: the ones
/// given and coarser levels of them, so that far ground reads few and does not shimmer, with how much
/// their slopes vary, which `height_strays` gives a land to roughen that ground by. An application
/// keeps one in the block its land reads.
pub struct HeightMap {
    levels: u32,
    heights: Allocation<f32>,
    /// Beside each, four halves (`HeightMap.slopes`).
    slopes: Allocation<[u32; 2]>,
    /// What the kernels take, one value.
    block: Allocation<HeightMapGpu>,
    arrange: ComputePipeline,
    slope: ComputePipeline,
    halve: ComputePipeline,
}

impl HeightMap {
    /// A map whose heights are yet to be [filled in](Self::fill).
    pub fn new(gpu: &Device, grid: HeightGrid) -> Result<Self> {
        grid.check()?;
        let levels = grid.side.ilog2() - 1;
        let count = (0..levels).map(|k| u64::from(grid.side >> k).pow(2)).sum();
        let pipeline = |entry| {
            let module: &ShaderModule = &height_levels::MODULE;
            let stage = ShaderStage::new(gpu, module, entry, SpecData::default())?;
            gpu.create_compute_pipeline(&stage, entry)
        };
        let heights = gpu.gpu_malloc(MemoryKind::DeviceLocal, count, "ground heights")?;
        let slopes = gpu.gpu_malloc(MemoryKind::DeviceLocal, count, "ground slopes")?;
        let mut block = gpu.gpu_malloc(MemoryKind::Upload, 1, "height map")?;
        let per_m = f64::from(grid.side) / grid.size;
        block.as_mut_slice().expect("upload memory is mapped")[0] = HeightMapGpu {
            heights: heights.gpu(),
            slopes: slopes.gpu().cast(),
            corner_x: grid.corner.x,
            corner_z: grid.corner.y,
            rate: (per_m * 2.0_f64.powi(32)).round() as u64,
            per_meter: per_m as f32,
            side: grid.side,
            levels,
            _pad: 0,
        };
        Ok(Self {
            levels,
            heights,
            slopes,
            block,
            arrange: pipeline("arrange")?,
            slope: pipeline("slopes")?,
            halve: pipeline("halve")?,
        })
    }

    /// The map as the land's kernels take it.
    pub fn gpu(&self) -> HeightMapGpu {
        self.block.as_slice().expect("upload memory is mapped")[0]
    }

    /// Records the kernels that fill the map in from the heights at `rows`, in m, laid out as
    /// [`HeightGrid`] says. They wait for whatever reads the map before them on `list`'s queue, and
    /// later passes of any stage may read it. `gpu` holds what the kernels take, which has to live
    /// until they have run.
    pub fn fill(
        &self,
        gpu: &Device,
        list: &mut CommandList,
        rows: GpuPtr<f32>,
    ) -> Result<Allocation<height_levels::Root>> {
        let mut roots = gpu.gpu_malloc::<height_levels::Root>(
            MemoryKind::Upload,
            u64::from(self.levels),
            "height levels",
        )?;
        let mapped = roots.as_mut_slice().expect("upload memory is mapped");
        for (root, level) in mapped.iter_mut().zip(0..) {
            *root = height_levels::Root {
                map: self.block.gpu(),
                rows,
                level,
                _pad0: 0,
                _pad1: 0,
            };
        }
        list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        let coarser = (1..self.levels).map(|level| (level, &self.halve));
        for (level, pipeline) in [(0, &self.arrange), (0, &self.slope)]
            .into_iter()
            .chain(coarser)
        {
            let groups = (self.gpu().side >> level).div_ceil(GROUP);
            let root = roots.gpu().offset(u64::from(level));
            list.dispatch(pipeline, root, [groups, groups, 1]);
            list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        }
        Ok(roots)
    }

    /// Bytes of its heights and slopes.
    pub fn bytes(&self) -> u64 {
        size_of::<f32>() as u64 * self.heights.len()
            + size_of::<[u32; 2]>() as u64 * self.slopes.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slope comes out as itself, and the slopes given are those of the surface.
    #[test]
    fn a_surface_has_the_slopes_it_gives() {
        let grid = HeightGrid {
            corner: IVec2::new(-10, 30),
            size: 40.0,
            side: 32,
        };
        let (mut plane, mut bumps) = (Vec::new(), Vec::new());
        for i in 0..32 * 32 {
            let at = |k: usize| (k as f64 + 0.5) * 1.25;
            let (x, z) = (at(i % 32) - 10.0, at(i / 32) + 30.0);
            plane.push((3.0 + 0.25 * x - 0.5 * z) as f32);
            bumps.push((x.sin() + (0.7 * z).cos()) as f32);
        }
        for i in 0..200 {
            let (x, z) = (
                f64::from(i * 37 % 101) * 0.27 - 4.0,
                f64::from(i) * 0.13 + 36.0,
            );
            let (height, slope) = grid.surface(&plane, x, z);
            assert!(
                (height - (3.0 + 0.25 * x - 0.5 * z)).abs() < 1e-5,
                "{height}"
            );
            assert!((slope - DVec2::new(0.25, -0.5)).length() < 1e-5, "{slope}");

            let (_, slope) = grid.surface(&bumps, x, z);
            let h = |x: f64, z: f64| grid.surface(&bumps, x, z).0;
            let e = 1e-4;
            let measured =
                DVec2::new(h(x + e, z) - h(x - e, z), h(x, z + e) - h(x, z - e)) / (2.0 * e);
            assert!((slope - measured).length() < 1e-4, "{slope} {measured}");
        }
    }
}
