//! The sea water the examples shade through `orr_ocean`'s linked `OceanSurface`.

use orr::pack::material::{Material, slot};
use orr::scene::{BoundTexture, MaterialGpu};
use orr_ocean::OceanState;

use crate::linked_ocean::surface;

/// Pure water's absorption, 1/m, at Rec.2020's primaries, 630, 532 and 467 nm: Pope and Fry's
/// integrating-cavity measurements (Applied Optics 36, 1997) at 630, 530 and 470 nm.
const ABSORPTION: [f32; 3] = [0.2916, 0.0434, 0.0106];
/// Clear ocean water's scattering, 1/m, from Petzold's measurements at 514 nm, taken as the
/// same at every wavelength.
const SCATTERING: f32 = 0.037;
/// The Henyey-Greenstein mean cosine whose share of scattering backward is that of Petzold's
/// average particle phase function.
const MEAN_COSINE: f32 = 0.9185;
/// The path `transmission_color` is stated over, m.
const DEPTH: f32 = 10.0;

/// Clear ocean water over `ocean`'s waves, with the ocean's whitecaps and wave-slope roughness
/// from the linked surface: a smooth dielectric of seawater's index over a medium that absorbs as
/// pure water does and scatters forward as clear ocean water does.
pub fn water(ocean: &OceanState) -> MaterialGpu {
    let water = Material {
        base_color: [1.0; 3],
        specular_roughness: 0.0,
        specular_ior: 1.34,
        transmission_weight: 1.0,
        transmission_color: ABSORPTION.map(|a| (-(a + SCATTERING) * DEPTH).exp()),
        transmission_depth: DEPTH,
        transmission_scatter: [SCATTERING * DEPTH; 3],
        transmission_scatter_anisotropy: MEAN_COSINE,
        ..Material::default()
    };
    let mut water = MaterialGpu::new(&water, &[BoundTexture::NONE; slot::COUNT]);
    water.surface = u32::from(surface::OCEAN);
    water.data = ocean.data().0;
    water
}
