//! The sea the examples lay in a scene with `orr_terrain`'s ocean: its water, and the producer entry
//! and transform that put it there.

use orr::gpu::Device;
use orr::math::{DVec3, Vec3};
use orr::pack::material::{Material, slot};
use orr::scene::{
    BoundTexture, GroupKind, GroupWriter, MaterialGpu, MaterialId, ProducerId, SceneCompute,
    SceneId, TransformGroupDesc, TransformGroupId,
};
use orr::{Frame, SceneWriter};
use orr_terrain::Result;
use orr_terrain::ocean::{Ocean, OceanPatches, OceanState, Pipelines};

/// Pure water's absorption, 1/m, at Rec.2020's primaries, 630, 532 and 467 nm: Pope and Fry's
/// integrating-cavity measurements (Applied Optics 36, 1997) at 630, 530 and 470 nm.
const ABSORPTION: [f32; 3] = [0.2916, 0.0434, 0.0106];
/// The seawater molecules' scattering, 1/m, at the same wavelengths:
/// $0.00288\,(\lambda / 500\,\text{nm})^{-4.32}$ (Morel 1974). Half of it goes backward.
const MOLECULES: [f32; 3] = [0.00106, 0.00220, 0.00387];
/// The scattering of the particles in clear ocean water, 1/m, from Petzold's measurements at
/// 514 nm, taken as the same at every wavelength, and the share of it that goes backward in his
/// average particle phase function.
const PARTICLES: f32 = 0.037;
const PARTICLES_BACKWARD: f32 = 0.0183;
/// The mean cosine of the one Henyey-Greenstein phase function that stands for both, and the
/// share it scatters backward, $\frac{1 - g}{2g}\left(\frac{1 + g}{\sqrt{1 + g^2}} - 1\right)$:
/// about what the two together do.
const MEAN_COSINE: f32 = 0.8;
const BACKWARD: f32 = 0.0507;
/// The path `transmission_color` is stated over, m.
const DEPTH: f32 = 10.0;
const SEAWATER_IOR: f32 = 1.34;

fn backscattering() -> [f32; 3] {
    MOLECULES.map(|m| 0.5 * m + PARTICLES_BACKWARD * PARTICLES)
}

/// Open water seen from above, with the far side of the water column out of sight.
pub fn deep_water() -> Material {
    // Gordon et al. (1975) approximate the upward share below the surface by
    // 0.33 b_b / (a + b_b). Radiance leaving the water falls by the squared index.
    let back = backscattering();
    let base_color =
        std::array::from_fn(|i| 0.33 * back[i] / (ABSORPTION[i] + back[i]) / SEAWATER_IOR.powi(2));
    Material {
        base_color,
        specular_ior: SEAWATER_IOR,
        // Match the peak of a sea with Cox and Munk's mean square slope in
        // a light wind (1 m/s). OpenPBR squares roughness to get GGX alpha.
        specular_roughness: (0.003_f32 + 0.00512).sqrt().sqrt(),
        ..Material::default()
    }
}

/// The virtual ground returns the water's hemispherical reflectance to the atmosphere.
/// Include the surface reflection with the same Fresnel fit as `bsdf_mean_albedo`.
pub fn deep_water_albedo(water: &Material) -> Vec3 {
    let eta = water.specular_ior;
    let fresnel = (eta - 1.0) / (4.08567 + 1.00071 * eta);
    Vec3::from_array(water.base_color).lerp(Vec3::from_array(water.specular_color), fresnel)
}

/// Clear ocean water over `ocean`'s waves, with the ocean's whitecaps and wave-slope roughness
/// from the linked `OceanSurface`, whose id is `surface`: a smooth dielectric of seawater's index
/// over a medium that absorbs as pure water does and scatters as much light back up as clear ocean
/// water does, which is what gives the sea its color.
pub fn water(ocean: &OceanState, surface: u8) -> MaterialGpu {
    let scattering = backscattering().map(|b| b / BACKWARD);
    let extinction: [f32; 3] = std::array::from_fn(|i| ABSORPTION[i] + scattering[i]);
    let water = Material {
        base_color: [1.0; 3],
        specular_roughness: 0.0,
        specular_ior: SEAWATER_IOR,
        transmission_weight: 1.0,
        transmission_color: extinction.map(|e| (-e * DEPTH).exp()),
        transmission_depth: DEPTH,
        transmission_scatter: scattering.map(|s| s * DEPTH),
        transmission_scatter_anisotropy: MEAN_COSINE,
        ..Material::default()
    };
    let mut water = MaterialGpu::new(&water, &[BoundTexture::NONE; slot::COUNT]);
    water.surface = u32::from(surface);
    water.data = ocean.data().0;
    water
}

/// The first ring's narrowest cells, m, and the most rings.
const CELL: f32 = 4.0;
const RINGS: u32 = 12;
/// What the tessellator may dice the water into.
const MAX_CLUSTERS: u32 = 16_384;

/// A sea in a scene, out to the horizon. The scene's kernels link `OceanDisplacement`
/// and `OceanSurface`.
///
/// The water is one sheet at height 0 and goes on under the land, so the ground beside a shore
/// reaches down to the sea floor.
pub struct Sea {
    pub ocean: OceanState,
    pub patches: OceanPatches,
    pub water: MaterialId,
    id: ProducerId,
    sheet: TransformGroupId,
}

impl Sea {
    /// Puts `ocean` in `scene` as entry `id`, with the ids its linked
    /// `OceanDisplacement` and `OceanSurface` have.
    pub fn new(
        gpu: &Device,
        pipelines: Pipelines,
        f: &mut Frame<'_>,
        scene: SceneId,
        ocean: &Ocean,
        id: ProducerId,
        [displacement, surface]: [u8; 2],
    ) -> Result<Self> {
        let mut ocean = OceanState::new(gpu, pipelines, ocean)?;
        let mut patches = OceanPatches::new(gpu, pipelines, CELL, RINGS)?;
        let water = f.materials().create(&water(&ocean, surface))?;
        let placement = patches.follow(&mut ocean, DVec3::ZERO);
        let mut w = f.scene(scene)?;
        let sheet = w.create_transform_group(&TransformGroupDesc {
            count: 1,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor: placement.anchor,
        })?;
        w.transforms(sheet, 0, 1)?[0] = placement.transform.into();
        w.set_producer(
            id,
            Some(&patches.desc(&ocean, displacement, &[water], (sheet, 0), MAX_CLUSTERS)),
        )?;
        Ok(Self {
            ocean,
            patches,
            water,
            id,
            sheet,
        })
    }

    /// Puts the water under `eye`: once a frame, before [`record`](Self::record).
    pub fn follow(&mut self, w: &mut SceneWriter<'_>, eye: DVec3) -> Result<()> {
        let placement = self.patches.follow(&mut self.ocean, eye);
        w.move_transform_group(self.sheet, placement.anchor)?;
        w.transforms(self.sheet, 0, 1)?[0] = placement.transform.into();
        Ok(())
    }

    /// Advances the waves by `dt` seconds and emits the water, during scene compute.
    pub fn record(&mut self, cx: &mut SceneCompute<'_, '_>, dt: f32) -> Result<()> {
        self.ocean.record(cx, dt)?;
        self.patches.record(cx, &self.ocean, self.id)
    }
}
