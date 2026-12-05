// Per wavelength (um, every 5 nm from 360 to 830 nm), each Rec.2020 channel's share of a D65
// white (`orr_color::d65_rec2020_density`), normalized per channel over these samples. Negative
// where the channel's color matching function is.

use std::sync::LazyLock;

use orr_color::{CIE_1931_CMF_FIRST_NM, CIE_1931_CMF_STEP_NM, d65_rec2020_density};

pub static SPECTRAL_WEIGHTS: LazyLock<[(f64, [f64; 3]); 95]> = LazyLock::new(|| {
    let nm = |i: usize| CIE_1931_CMF_FIRST_NM + CIE_1931_CMF_STEP_NM * i as f64;
    let rgb: [[f64; 3]; 95] = std::array::from_fn(|i| d65_rec2020_density(nm(i)).to_array());
    let sums = [0, 1, 2].map(|c| rgb.iter().map(|r| r[c]).sum::<f64>());
    std::array::from_fn(|i| (nm(i) / 1000.0, [0, 1, 2].map(|c| rgb[i][c] / sums[c])))
});
