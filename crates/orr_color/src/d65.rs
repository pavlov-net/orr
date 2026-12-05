use std::sync::LazyLock;

use orr_math::DVec3;

use crate::{CIE_1931_CMF, CIE_1931_CMF_FIRST_NM, CIE_1931_CMF_STEP_NM, RgbPrimaries};

/// CIE standard illuminant D65's relative spectral power at the wavelengths of
/// [`CIE_1931_CMF`], 100 at 560 nm. Licensed under CC BY-SA 4.0, unlike the rest of this crate:
/// see `THIRD_PARTY_LICENSES.md`.
pub const CIE_D65: [f64; 95] = include!("d65.in");

/// The Rec.2020 color matching functions times D65 at each row of [`CIE_1931_CMF`].
fn d65_rec2020(i: usize) -> DVec3 {
    RgbPrimaries::REC2020.xyz_to_rgb() * DVec3::from(CIE_1931_CMF[i]) * CIE_D65[i]
}

/// Each channel's integral of [`d65_rec2020`], linear between rows.
static INTEGRAL: LazyLock<DVec3> = LazyLock::new(|| {
    (1..CIE_D65.len())
        .map(|i| (d65_rec2020(i - 1) + d65_rec2020(i)) * (0.5 * CIE_1931_CMF_STEP_NM))
        .sum()
});

/// Each Rec.2020 channel's share of a D65 white per nm at `nm`: the channel's CIE 1931 2-deg
/// matching function times CIE D65, linear between their 5 nm rows and integrating to 1 over
/// 360 to 830 nm. Negative where the channel's matching function is, and 0 outside that range.
pub fn d65_rec2020_density(nm: f64) -> DVec3 {
    let t = (nm - CIE_1931_CMF_FIRST_NM) / CIE_1931_CMF_STEP_NM;
    let last = CIE_D65.len() - 1;
    if !(0.0..=last as f64).contains(&t) {
        return DVec3::ZERO;
    }
    let i = (t as usize).min(last - 1);
    d65_rec2020(i).lerp(d65_rec2020(i + 1), t - i as f64) / *INTEGRAL
}

#[cfg(test)]
mod tests {
    use super::*;

    /// D65 is Rec.2020's white, so its channels' integrals agree to the tables' rounding.
    #[test]
    fn d65_is_white_in_rec2020() {
        let i = *INTEGRAL;
        assert!((i / i.y - DVec3::ONE).abs().max_element() < 2e-4, "{i}");
    }
}
