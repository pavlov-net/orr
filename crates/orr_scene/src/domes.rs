//! Domes: light from a distant environment, UsdLux's `DomeLight`, which a scene adds to the light
//! of the environment its kernels link. A placed partition adds its own
//! ([`crate::Partition::domes`]); a consumer adds others with [`crate::SceneWriter::add_dome`].

use orr_gpu::{DEFAULT_ENVIRONMENT, SamplerIndex, TextureIndex};
use orr_math::{Affine3, Quat, Vec3};
use orr_pack::AffineRows;

use crate::{DomeGpu, EnvironmentData};

/// A dome of one scene, which the scene hands out again once the frame that removed it has
/// completed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DomeId(pub u32);

/// Light from a distant environment: [`map`](Dome::map), a cooked equal-area octahedral map, looked
/// up at [`rotation`](Dome::rotation) of a world direction, times [`color`](Dome::color), linear
/// Rec.2020; with `map` [`TextureIndex::NONE`], `color` from every direction. Every ray that leaves
/// the scene meets it, the camera's too, and its light adds to the linked environment's and every
/// other dome's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dome {
    /// The map's texture.
    pub map: TextureIndex,
    /// The map's `TextureHeader::primaries`, 0 without one.
    pub primaries: u8,
    /// From world directions to the map's frame.
    pub rotation: Quat,
    /// Linear Rec.2020.
    pub color: Vec3,
}

/// `d`'s record, its map read through `sampler`.
pub(crate) fn dome_gpu(d: &Dome, sampler: SamplerIndex) -> DomeGpu {
    DomeGpu {
        map: d.map,
        sampler,
        from_world: AffineRows::from(Affine3::from_quat(d.rotation)).rows,
        color: d.color.to_array(),
        primaries: d.primaries.into(),
        ..bytemuck::Zeroable::zeroed()
    }
}

/// The default environment map's data is one dome's record, which the scene's
/// [`set_environment`](crate::SceneWriter::set_environment) points at.
impl EnvironmentData for DomeGpu {
    const TYPE: &'static str = DEFAULT_ENVIRONMENT;
    const NULL_SAFE: bool = true;
}
