//! What a field grows, and the patches it takes to cover it.

use crate::shaders::grass::blades;

/// How far in m patches of size 1 stand apart along a row, and the rows from each other. They are
/// staggered close to a hexagonal lattice, which round patches cover most evenly.
pub(crate) const SPACING: f32 = blades::SPACING as f32;
pub(crate) const ROW: f32 = blades::ROW_QUARTERS as f32 / 4.0;
/// The most a palette entry's height variance and the ground's dryness scale a blade
/// (`palette.slang`).
pub(crate) const HEIGHT_VARIANCE_MAX: f32 = 0.9;

/// What a field grows. Fixed for the life of a [`Grass`](super::Grass) and of the patches cooked
/// for it, which must be the same settings'.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrassSettings {
    /// Blades per m^2 where the site's cover is 1, in the thinnest and the thickest stands. They
    /// drift from one to the other over several m.
    pub density: [f32; 2],
    /// How far from the eye patches of blades stand, m on the ground plane. They thin out over the
    /// last of it.
    pub range: f32,
    /// The patches that may stand at once. Level ground takes about 25 000 for a range of 1 km;
    /// broken ground takes more and smaller ones. Where they would not suffice, patches grow with
    /// the distance sooner.
    pub patches: u32,
    /// A blade's height in m, shortest and tallest, before its place scales it.
    pub height: [f32; 2],
    /// A blade's width at its root in m, narrowest and widest.
    pub width: [f32; 2],
    /// The size in m of the tufts blades gather in, at most [`TUFT_MAX`].
    pub tuft_size: f32,
    /// How tightly blades gather in tufts, 0 to 1: 0 spreads them evenly, as on a lawn.
    pub tuftedness: f32,
}

/// The largest [`GrassSettings::tuft_size`], m: a tuft is part of one patch.
pub const TUFT_MAX: f32 = 0.35;

impl Default for GrassSettings {
    fn default() -> Self {
        Self {
            density: [400.0, 700.0],
            range: 1000.0,
            patches: 40_000,
            height: [0.15, 0.31],
            width: [0.007, 0.014],
            tuft_size: 0.22,
            tuftedness: 0.7,
        }
    }
}

impl GrassSettings {
    /// Whether a field can be made with these settings.
    pub fn check(&self) -> crate::Result<()> {
        let ordered = |[lo, hi]: [f32; 2]| 0.0 < lo && lo <= hi && hi.is_finite();
        let sized = self.range.is_finite()
            && self.range > 0.0
            && ordered(self.density)
            && ordered(self.height)
            && ordered(self.width)
            && self.tuft_size > 0.0
            && self.tuft_size <= TUFT_MAX
            && (0.0..=1.0).contains(&self.tuftedness);
        if !sized {
            return Err(crate::Error::Input(
                "the settings need a range, densities, heights and widths above 0, each pair from smaller to larger, tufts above 0 m and up to TUFT_MAX, and a tuftedness from 0 to 1",
            ));
        }
        Ok(())
    }

    /// The blades per m^2 of a patch that is `thick` of the way from the thinnest to the thickest.
    pub(crate) fn thickness(&self, thick: f32) -> f32 {
        let [thin, full] = self.density;
        thin + (full - thin) * thick
    }
}

/// How the field moves and how uneven it stands, free to change between frames
/// ([`Grass::look`](super::Grass::look)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    /// How far from the eye the patches of single blades stand, m. Past it patches are twice as
    /// wide, of half as many blades that are twice as wide, and again each time the distance
    /// doubles. The default suits views of about 1440 rows over 60 degrees: scale it with a
    /// view's rows and its zoom.
    pub near: f32,
    /// How far a blade leans, in m per m of its height, for each m/s of wind.
    pub lean: f32,
    /// The size of a gust in m.
    pub gust_size: f32,
    /// The share of their height by which stands grow taller and shorter across the field, 0 to 1.
    pub unevenness: f32,
    /// How far in m it is from a tall stand to a short one.
    pub uneven_size: f32,
}

impl Default for Look {
    fn default() -> Self {
        Self {
            near: 64.0,
            lean: 0.1,
            gust_size: 9.0,
            unevenness: 0.25,
            uneven_size: 6.0,
        }
    }
}
