//! The height maps of the land under the water, each twice as wide as the one before, filled about the
//! viewer from the land an application links.

use orr::gpu::{
    Device, Format, GpuAddress, Hazards, ImageSlots, Recorded, Stages, StorageImageIndex, Texture,
    TextureDesc, TextureIndex, TextureMemory, TextureUsage, ViewDesc,
};
use orr::scene::SceneCompute;
use orr_math::{DVec2, DVec3, Vec3Swizzles};

use super::chart::Chart;
use super::state::Pipelines;
use crate::gpu::OceanGpu;
use crate::shaders::ocean::shore::{GROUP, Root};
use crate::shaders::ocean::waves::{OCEAN_MAX_SHORES, SHORE_SIDE};
use crate::{Error, Result};

/// How many places along its side a map moves in as the viewer does.
const STEPS: f64 = 8.0;

/// How the water sees the land under it, which calms its waves where it is shallow: each cascade's
/// height by the TMA depth factor there, down to still water at the shore and over dry land. The
/// spectrum's own [`depth`](super::Spectrum::depth) sets the waves' speeds.
///
/// The land is the one the application links for its [`ground`](crate::ground), whose heights
/// [`OceanState::land`](super::OceanState::land) has the GPU read about the viewer into maps of 256
/// by 256, each twice as wide as the one before. Past the last one the depth at its edge goes on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shore {
    /// m between the heights of the first map.
    pub step: f32,
    /// How many maps there are, 1 to 12. They reach $100 \cdot 2^{\mathit{maps}}$ steps from the
    /// viewer.
    pub maps: u32,
}

impl Default for Shore {
    /// Heights 1 m apart about the viewer, and out to 25 km.
    fn default() -> Self {
        Self { step: 1.0, maps: 8 }
    }
}

impl Shore {
    pub(super) fn check(self) -> Result<()> {
        if !(self.step.is_finite() && self.step > 0.0) {
            return Err(Error::Input("a shore's heights are more than 0 m apart"));
        }
        if !(1..=OCEAN_MAX_SHORES).contains(&self.maps) {
            return Err(Error::Input("a shore has 1 to 12 height maps"));
        }
        Ok(())
    }

    /// m across map `map`.
    fn width(self, map: u32) -> f64 {
        f64::from(self.step) * f64::from(SHORE_SIDE) * f64::from(1_u32 << map)
    }

    /// The chart's point, m, at the corner of map `map` for a viewer at `at`.
    fn corner(self, map: u32, at: DVec2) -> DVec2 {
        let width = self.width(map);
        let step = width / STEPS;
        (at / step).round() * step - 0.5 * width
    }
}

/// The land as a frame's kernels read it.
#[derive(Clone, Copy)]
pub(super) struct Land {
    pub(super) data: GpuAddress,
    /// The world point its positions and heights are relative to.
    pub(super) origin: DVec3,
}

/// The maps on the GPU.
pub(super) struct Maps {
    shore: Shore,
    texture: Texture,
    sampled: TextureIndex,
    store: StorageImageIndex,
    _slots: ImageSlots,
    filled: Recorded<Filled>,
}

#[derive(Clone)]
struct Filled {
    /// The corner of each map as it was last filled.
    corners: Vec<Option<DVec2>>,
    /// The map to fill again next though it hasn't moved, as its land may have changed.
    turn: u32,
}

impl Maps {
    pub(super) fn new(device: &Device, shore: Shore) -> Result<Self> {
        let texture = device.create_texture(
            &TextureDesc {
                layers: shore.maps,
                ..TextureDesc::d2(
                    Format::R32Float,
                    SHORE_SIDE,
                    SHORE_SIDE,
                    TextureUsage::SAMPLED | TextureUsage::STORAGE,
                )
            },
            TextureMemory::Dedicated,
            "ocean shore",
        )?;
        let view = ViewDesc {
            kind: Some(orr::gpu::ViewKind::D2Array),
            ..ViewDesc::default()
        };
        let mut slots = ImageSlots::new(device);
        Ok(Self {
            shore,
            sampled: slots.sampled(&texture, &view)?,
            store: slots.storage(&texture, &view)?,
            texture,
            _slots: slots,
            filled: Recorded::new(Filled {
                corners: vec![None; shore.maps as usize],
                turn: 0,
            }),
        })
    }

    pub(super) fn shore(&self) -> Shore {
        self.shore
    }

    /// Has every map filled again, for a chart that has changed.
    pub(super) fn forget(&mut self) {
        self.filled.set(|f| f.corners.fill(None));
    }

    /// Fills the maps that a viewer at `at` of `chart` has moved out of the middle of, and one more in
    /// turn, from `land`, and tells `block` where they lie.
    pub(super) fn record(
        &mut self,
        cx: &mut SceneCompute<'_, '_>,
        pipelines: Pipelines,
        chart: &Chart,
        at: DVec2,
        land: Option<Land>,
        block: &mut OceanGpu,
    ) -> Result<()> {
        let filled = self.filled.record(cx.cmd);
        let shore = self.shore;
        block.shore = self.sampled.0;
        block.shore_levels = shore.maps;
        block.shore_scale = shore.width(0).recip() as f32;
        let corners: Vec<_> = (0..shore.maps).map(|map| shore.corner(map, at)).collect();
        for (map, (place, corner)) in block.shore_at.iter_mut().zip(&corners).enumerate() {
            *place = ((at - corner) / shore.width(map as u32))
                .as_vec2()
                .to_array();
        }
        let moved = |map: usize| filled.corners[map] != Some(corners[map]);
        let Some(land) = land else {
            return if (0..corners.len()).any(moved) {
                Err(Error::Input(
                    "an ocean with a shore takes the land of each frame that moves it",
                ))
            } else {
                Ok(())
            };
        };
        let turn = filled.turn as usize;
        let due: Vec<_> = (0..corners.len())
            .filter(|&map| map == turn || moved(map))
            .collect();
        if filled.corners.iter().all(Option::is_none) {
            cx.cmd.discard(&self.texture);
        }
        let axes = [chart.x, chart.x.cross(chart.up)];
        cx.cmd.begin_pass("ocean shore", false);
        for map in due {
            let step = shore.width(map as u32) / f64::from(SHORE_SIDE);
            let corner = chart.world(corners[map], 0.0) - land.origin;
            let [u, v] = axes.map(|axis| (axis * step).xz().as_vec2());
            let root = cx.put_root(&Root {
                land: land.data.0,
                heights: self.store,
                level: map as u32,
                along: [u.x, u.y, v.x, v.y],
                corner_x: corner.x as f32,
                corner_z: corner.z as f32,
                lift: -corner.y as f32,
                step: step as f32,
            })?;
            let groups = SHORE_SIDE / GROUP;
            cx.cmd
                .dispatch(cx.pipeline(pipelines.shore), root, [groups, groups, 1]);
            filled.corners[map] = Some(corners[map]);
        }
        cx.cmd
            .barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        cx.cmd.end_pass();
        filled.turn = (filled.turn + 1) % shore.maps;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `waves.slang` reads a map up to 0.4 of its width from the viewer's point along an axis.
    #[test]
    fn a_map_holds_what_is_read_of_it_wherever_the_viewer_is() {
        let shore = Shore::default();
        for i in 0..1000 {
            let at = DVec2::new(f64::from(i) * 17.3 - 9000.0, f64::from(i) * -31.7);
            for map in 0..shore.maps {
                let width = shore.width(map);
                let from = at - shore.corner(map, at);
                let edge = from.min(width - from).min_element();
                assert!(edge > 0.4 * width + shore.width(map) / f64::from(SHORE_SIDE));
            }
        }
    }
}
