//! The palette table: the colors and variance blades take by where they grow.

use orr_math::Vec3;

use crate::gpu::PaletteEntry;

/// Entries a field's palette table holds at most.
pub const PALETTE_CAPACITY: usize = 64;

/// The most of their height [`Palette::height_variance`] gives blades or takes from them.
const HEIGHT_VARIANCE_MAX: f32 = 0.9;
/// The share of an entry's dead blades that lie in dead patches, where it has patches; single
/// dead blades are the rest.
const DEAD_PATCH_SPLIT: f32 = 0.5;

/// One entry of a field's palette table: the colors of the blades that take it and how much
/// they vary. The site's `Cover.palette` picks an entry per blade, so a consumer lays the
/// table out by whatever varies across its ground, such as climate and how far along the
/// season a place is, and rewrites it as its calendar moves
/// ([`Grass::set_palettes`](super::Grass::set_palettes)).
///
/// Blades vary around the entry with zero mean: a stand's mean color is `live` mixed toward
/// `dry` by `dead_share`, and its mean height the unvaried one, on ground of neutral dryness.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Palette {
    /// Live blade albedo, linear Rec.709.
    pub live: [f32; 3],
    /// Dry or dead blade albedo, linear Rec.709.
    pub dry: [f32; 3],
    /// The share of blades that are dead, 0 to 1: half in dead patches where
    /// `dead_patch_size` is above 0, the rest as single blades. The ground's dryness scales
    /// the patch half.
    pub dead_share: f32,
    /// Per-blade color jitter: a value scale of 1 give or take this, and a hue turn of up to
    /// this many radians.
    pub color_jitter: f32,
    /// How much shorter blades stand in dead patches and taller between them: their heights scale
    /// by 1 give or take up to this, at most 0.9. It does nothing without dead patches;
    /// [`GrassSettings::height`](super::GrassSettings::height) says how much single blades differ.
    pub height_variance: f32,
    /// The size in m of dead patches; 0 leaves only single dead blades.
    pub dead_patch_size: f32,
}

impl Default for Palette {
    /// A uniform green: no dead blades, no jitter, no height variance.
    fn default() -> Self {
        let live = [0.18, 0.32, 0.11];
        Self {
            live,
            dry: live,
            dead_share: 0.0,
            color_jitter: 0.0,
            height_variance: 0.0,
            dead_patch_size: 0.0,
        }
    }
}

impl Palette {
    /// The entry as the kernels read it.
    pub(crate) fn entry(&self) -> PaletteEntry {
        let share = self.dead_share.clamp(0.0, 1.0);
        let (patch_frequency, patch_share) = if self.dead_patch_size > 0.0 {
            (self.dead_patch_size.recip(), share * DEAD_PATCH_SPLIT)
        } else {
            (0.0, 0.0)
        };
        // A blade is dead in a patch or, outside one, alone: patch + (1 - patch) * blade.
        let blade_share = (share - patch_share) / (1.0 - patch_share);
        let color = |c: [f32; 3]| orr_color::rec709_to_rec2020(Vec3::from(c).as_dvec3()).as_vec3();
        PaletteEntry {
            live_jitter: color(self.live)
                .extend(self.color_jitter.max(0.0))
                .to_array(),
            dry_blade_share: color(self.dry).extend(blade_share).to_array(),
            variance: [
                self.height_variance.clamp(0.0, HEIGHT_VARIANCE_MAX),
                patch_frequency,
                patch_share,
                0.0,
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A blade's chance to be dead, in a patch or alone, is the entry's dead share, with
    /// patches and without.
    #[test]
    fn dead_blades_make_up_the_dead_share() {
        for (dead_share, dead_patch_size) in [(0.3, 2.0), (0.3, 0.0), (1.0, 2.0), (0.0, 2.0)] {
            let e = Palette {
                dead_share,
                dead_patch_size,
                ..Palette::default()
            }
            .entry();
            let (patch, blade) = (e.variance[2], e.dry_blade_share[3]);
            let dead = patch + (1.0 - patch) * blade;
            assert!((dead - dead_share).abs() < 1e-6, "{dead} vs {dead_share}");
            assert_eq!(patch > 0.0, dead_patch_size > 0.0 && dead_share > 0.0);
        }
    }
}
