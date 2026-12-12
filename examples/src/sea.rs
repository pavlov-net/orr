//! The sea water the examples shade through `orr_ocean`'s linked `OceanSurface`.

use orr::pack::material::{Material, slot};
use orr::scene::{BoundTexture, MaterialGpu};
use orr_ocean::OceanState;

use crate::linked_ocean::surface;
use crate::rec2020;

/// Clear sea water over `ocean`'s waves: a dielectric that absorbs red first and scatters a
/// little, with the ocean's whitecaps and wave-slope roughness from the linked surface.
pub fn water(ocean: &OceanState) -> MaterialGpu {
    let water = Material {
        base_color: [1.0; 3],
        specular_roughness: 0.02,
        specular_ior: 1.333,
        transmission_weight: 1.0,
        transmission_color: rec2020([0.35, 0.72, 0.78]).to_array(),
        transmission_depth: 12.0,
        transmission_scatter: rec2020([0.25, 0.5, 0.55]).to_array(),
        ..Material::default()
    };
    let mut water = MaterialGpu::new(&water, &[BoundTexture::NONE; slot::COUNT]);
    water.surface = u32::from(surface::OCEAN);
    water.data = ocean.data().0;
    water
}
