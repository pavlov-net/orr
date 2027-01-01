//! Sound class: a recorded sound, and what a surface is made of as sound meets it.
//!
//! An entry has one payload blob, a whole sound file: FLAC, WAV, AIFF, MP3 or Ogg Vorbis, which its
//! first bytes tell apart as they do in a file of its own. It is stored without compression, so
//! [`Archive::stored_range`](crate::Archive::stored_range) gives the range of the archive a
//! decoder can stream it from.
//!
//! [`SoundMaterial`] is the type a [`Material`](crate::material::Material) carries in
//! [`Material::sound`](crate::material::Material::sound), with what each type does to sound.

use crate::{Error, Result};

/// The sound class's format version, the [`Entry::schema`](crate::Entry::schema) of its entries.
pub const SCHEMA: u16 = 1;

/// The centers of the octave bands [`SoundValues::absorption`] is given in, in Hz.
pub const BANDS: [f32; 8] = [62.5, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0];

/// What a surface is made of, as sound meets it.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Deserialize),
    serde(rename_all = "snake_case")
)]
pub enum SoundMaterial {
    /// Not stated, and nothing tells: an average of what rooms are made of.
    #[default]
    Unknown = 0,
    /// Concrete and cement.
    Concrete,
    /// Bare brick.
    Brick,
    /// Natural stone, rock and marble.
    Stone,
    /// Tiles, porcelain and terracotta.
    Ceramic,
    /// Asphalt.
    Asphalt,
    /// Plasterboard, plaster and stucco.
    Plaster,
    /// Glass and mirrors.
    Glass,
    /// Any metal.
    Metal,
    /// Wood, bark and bamboo.
    Wood,
    /// Plastic, vinyl and hard composites.
    Plastic,
    /// Rubber.
    Rubber,
    /// Curtains, clothes, upholstery, fur and hair.
    Fabric,
    /// Carpets and rugs.
    Carpet,
    /// Leather.
    Leather,
    /// Paper and cardboard.
    Paper,
    /// Foam, mineral wool and other soft linings that soak up sound.
    Foam,
    /// People and animals.
    Skin,
    /// Loose soil and mud.
    Soil,
    /// Gravel and rubble.
    Gravel,
    /// Dry sand.
    Sand,
    /// Grass and moss, with the ground below.
    Grass,
    /// Leaves. Sound passes them whole: they are smaller than most of its wavelengths.
    Foliage,
    /// Settled snow.
    Snow,
    /// Ice.
    Ice,
    /// Water.
    Water,
}

/// What a [`SoundMaterial`] does to sound.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SoundValues {
    /// The share of the energy that arrives from all directions and does not come back, per band of
    /// [`BANDS`].
    pub absorption: [f32; 8],
    /// The share of what comes back that leaves in all directions rather than as from a mirror.
    pub scattering: f32,
    /// In kg/m³. With the thickness of what sound meets it gives the mass that holds sound back.
    pub density: f32,
    /// How thick a sheet with nothing behind its surface is taken to be, in meters.
    pub thickness: f32,
}

impl SoundMaterial {
    /// Every type, by its value.
    pub const ALL: [Self; 26] = [
        Self::Unknown,
        Self::Concrete,
        Self::Brick,
        Self::Stone,
        Self::Ceramic,
        Self::Asphalt,
        Self::Plaster,
        Self::Glass,
        Self::Metal,
        Self::Wood,
        Self::Plastic,
        Self::Rubber,
        Self::Fabric,
        Self::Carpet,
        Self::Leather,
        Self::Paper,
        Self::Foam,
        Self::Skin,
        Self::Soil,
        Self::Gravel,
        Self::Sand,
        Self::Grass,
        Self::Foliage,
        Self::Snow,
        Self::Ice,
        Self::Water,
    ];

    /// The type of value `v`.
    pub fn from_u8(v: u8) -> Result<Self> {
        let found = Self::ALL.get(usize::from(v)).copied();
        found.ok_or(Error::Malformed("sound material"))
    }

    /// The type [`Self::name`] calls `name`.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.name() == name)
    }

    /// Its name in files and reports, in lower case.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Concrete => "concrete",
            Self::Brick => "brick",
            Self::Stone => "stone",
            Self::Ceramic => "ceramic",
            Self::Asphalt => "asphalt",
            Self::Plaster => "plaster",
            Self::Glass => "glass",
            Self::Metal => "metal",
            Self::Wood => "wood",
            Self::Plastic => "plastic",
            Self::Rubber => "rubber",
            Self::Fabric => "fabric",
            Self::Carpet => "carpet",
            Self::Leather => "leather",
            Self::Paper => "paper",
            Self::Foam => "foam",
            Self::Skin => "skin",
            Self::Soil => "soil",
            Self::Gravel => "gravel",
            Self::Sand => "sand",
            Self::Grass => "grass",
            Self::Foliage => "foliage",
            Self::Snow => "snow",
            Self::Ice => "ice",
            Self::Water => "water",
        }
    }

    /// What it does to sound.
    ///
    /// Absorption comes from these sources, and a band one does not give takes the nearest it does:
    /// - Brick, metal, ice and water: the room materials of Resonance Audio (Apache-2.0).
    /// - The other solids and linings: the annex of Vorländer, *Auralization* (2008), 125 Hz to
    ///   8 kHz. Asphalt, rubber and plastic share its row for thin floorings on concrete, paper takes
    ///   that of thin plywood, leather that of leather seats and skin that of an audience.
    /// - Soil to grass and snow: the random-incidence absorption of a locally reacting ground with
    ///   the impedance of Delany and Bazley (1970) at the effective flow resistivities of the FHWA's
    ///   Traffic Noise Model: 500 cgs rayl for loose soil and gravel, 300 for a lawn and 40 for
    ///   granular snow.
    /// - Unknown: the mean of concrete, brick, stone, ceramic, plaster, glass, metal, wood, plastic,
    ///   fabric and carpet.
    ///
    /// Scattering runs between the 0.1 of a large smooth surface and the 0.7 of an audience that
    /// Christensen and Rindel give (*A new scattering method that combines roughness and
    /// diffraction effects*, Forum Acusticum 2005), by how uneven the surface is at a scale meshes
    /// leave out. Densities are common handbook values.
    #[rustfmt::skip]
    pub const fn values(self) -> SoundValues {
        const fn of(
            absorption: [f32; 8],
            scattering: f32,
            density: f32,
            thickness: f32,
        ) -> SoundValues {
            SoundValues { absorption, scattering, density, thickness }
        }
        match self {
            Self::Unknown => of([0.08, 0.08, 0.09, 0.12, 0.11, 0.12, 0.14, 0.15], 0.2, 1000.0, 0.02),
            Self::Concrete => of([0.01, 0.01, 0.01, 0.02, 0.02, 0.02, 0.05, 0.05], 0.1, 2300.0, 0.15),
            Self::Brick => of([0.03, 0.03, 0.03, 0.03, 0.04, 0.05, 0.07, 0.14], 0.2, 1800.0, 0.1),
            Self::Stone => of([0.02, 0.02, 0.02, 0.03, 0.04, 0.05, 0.05, 0.05], 0.2, 2600.0, 0.15),
            Self::Ceramic => of([0.01, 0.01, 0.01, 0.01, 0.02, 0.02, 0.02, 0.02], 0.1, 2300.0, 0.01),
            Self::Asphalt => of([0.02, 0.02, 0.03, 0.03, 0.03, 0.03, 0.02, 0.02], 0.1, 2300.0, 0.05),
            Self::Plaster => of([0.15, 0.15, 0.1, 0.06, 0.04, 0.04, 0.05, 0.05], 0.1, 850.0, 0.013),
            Self::Glass => of([0.1, 0.1, 0.05, 0.04, 0.03, 0.03, 0.03, 0.03], 0.1, 2500.0, 0.004),
            Self::Metal => of([0.035, 0.04, 0.04, 0.05, 0.05, 0.05, 0.07, 0.09], 0.1, 7800.0, 0.002),
            Self::Wood => of([0.18, 0.18, 0.12, 0.1, 0.09, 0.08, 0.07, 0.07], 0.1, 700.0, 0.02),
            Self::Plastic => of([0.02, 0.02, 0.03, 0.03, 0.03, 0.03, 0.02, 0.02], 0.1, 1100.0, 0.003),
            Self::Rubber => of([0.02, 0.02, 0.03, 0.03, 0.03, 0.03, 0.02, 0.02], 0.1, 1200.0, 0.005),
            Self::Fabric => of([0.3, 0.3, 0.45, 0.65, 0.56, 0.59, 0.71, 0.71], 0.3, 250.0, 0.002),
            Self::Carpet => of([0.03, 0.03, 0.09, 0.25, 0.31, 0.33, 0.44, 0.44], 0.2, 200.0, 0.009),
            Self::Leather => of([0.4, 0.4, 0.5, 0.58, 0.61, 0.58, 0.5, 0.5], 0.3, 900.0, 0.002),
            Self::Paper => of([0.42, 0.42, 0.21, 0.1, 0.08, 0.06, 0.06, 0.06], 0.2, 700.0, 0.003),
            Self::Foam => of([0.23, 0.23, 0.59, 0.86, 0.86, 0.86, 0.86, 0.86], 0.3, 40.0, 0.05),
            Self::Skin => of([0.16, 0.16, 0.29, 0.55, 0.8, 0.92, 0.9, 0.9], 0.7, 1000.0, 0.2),
            Self::Soil => of([0.07, 0.11, 0.16, 0.25, 0.37, 0.51, 0.66, 0.79], 0.3, 1500.0, 0.1),
            Self::Gravel => of([0.07, 0.11, 0.16, 0.25, 0.37, 0.51, 0.66, 0.79], 0.5, 1700.0, 0.1),
            Self::Sand => of([0.07, 0.11, 0.16, 0.25, 0.37, 0.51, 0.66, 0.79], 0.3, 1600.0, 0.1),
            Self::Grass => of([0.09, 0.15, 0.23, 0.33, 0.47, 0.62, 0.76, 0.86], 0.5, 1400.0, 0.1),
            Self::Foliage => of([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.0, 0.0, 0.0),
            Self::Snow => of([0.32, 0.46, 0.61, 0.75, 0.85, 0.9, 0.92, 0.93], 0.3, 300.0, 0.1),
            Self::Ice => of([0.006, 0.008, 0.008, 0.013, 0.015, 0.02, 0.025, 0.05], 0.1, 917.0, 0.05),
            Self::Water => of([0.006, 0.008, 0.008, 0.013, 0.015, 0.02, 0.025, 0.05], 0.1, 1000.0, 0.1),
        }
    }
}

impl From<SoundMaterial> for u8 {
    fn from(m: SoundMaterial) -> Self {
        m as Self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_and_names_lead_back_to_their_type() {
        for (i, m) in SoundMaterial::ALL.into_iter().enumerate() {
            assert_eq!(m as usize, i);
            assert_eq!(SoundMaterial::from_u8(i as u8).unwrap(), m);
            assert_eq!(SoundMaterial::from_name(m.name()), Some(m));
        }
        assert!(SoundMaterial::from_u8(SoundMaterial::ALL.len() as u8).is_err());
    }

    /// The absorption of grounds is that of their flow resistivity, averaged over a diffuse field
    /// (Paris' formula): $\int_0^{\pi/2} \alpha(\theta) \sin 2\theta \, d\theta$.
    #[test]
    fn grounds_absorb_as_their_flow_resistivity_says() {
        let absorption = |resistivity: f64, hz: f64| {
            let x = hz / resistivity;
            let (r, i) = (1.0 + 9.08 * x.powf(-0.75), 11.9 * x.powf(-0.73));
            let n = 1000;
            let share = |k: u32| {
                let t = (f64::from(k) + 0.5) / f64::from(n) * std::f64::consts::FRAC_PI_2;
                // 1 - |(Z cos t - 1) / (Z cos t + 1)|^2
                let c = t.cos();
                let alpha = 4.0 * r * c / ((r * c + 1.0).powi(2) + (i * c).powi(2));
                alpha * (2.0 * t).sin() * std::f64::consts::FRAC_PI_2 / f64::from(n)
            };
            (0..n).map(share).sum::<f64>()
        };
        for (m, resistivity) in [
            (SoundMaterial::Soil, 500.0),
            (SoundMaterial::Gravel, 500.0),
            (SoundMaterial::Sand, 500.0),
            (SoundMaterial::Grass, 300.0),
            (SoundMaterial::Snow, 40.0),
        ] {
            for (have, hz) in m.values().absorption.into_iter().zip(BANDS) {
                let want = absorption(resistivity, f64::from(hz));
                assert!(
                    (f64::from(have) - want).abs() < 0.006,
                    "{m:?} at {hz} Hz: {want}"
                );
            }
        }
    }
}
