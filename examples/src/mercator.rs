//! Transverse Mercator projections of GRS80, which national grids and UTM are.

use serde::Deserialize;

/// A transverse Mercator projection of GRS80. Map points are meters east and north, geodetic ones
/// latitude and longitude in degrees.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct TransverseMercator {
    /// The central meridian, degrees.
    pub meridian: f64,
    /// The scale on it.
    pub scale: f64,
    pub false_east: f64,
    pub false_north: f64,
}

/// GRS80's flattening.
const F: f64 = 1.0 / 298.257_222_101;
/// GRS80's third flattening.
const N: f64 = F / (2.0 - F);
/// The radius of the sphere with GRS80's meridian length.
const RECTIFYING: f64 = 6_378_137.0 / (1.0 + N) * (1.0 + N * N / 4.0 + N * N * N * N / 64.0);

/// The harmonics' amplitudes in a Krüger series, from each one's coefficients of `N` to `N^4`.
/// The terms left out come to micrometers.
fn harmonics(series: [[f64; 4]; 4]) -> [f64; 4] {
    series.map(|c| N * (c[0] + N * (c[1] + N * (c[2] + N * c[3]))))
}

/// `z + sum(c[j] sin(2 (j + 1) z))` of the complex `z`.
fn krueger([re, im]: [f64; 2], c: [f64; 4]) -> [f64; 2] {
    let (mut x, mut y) = (re, im);
    for (j, c) in (1..).zip(c) {
        let k = 2.0 * f64::from(j);
        x += c * (k * re).sin() * (k * im).cosh();
        y += c * (k * re).cos() * (k * im).sinh();
    }
    [x, y]
}

impl TransverseMercator {
    /// The map point at a latitude and longitude.
    pub fn project(&self, [latitude, longitude]: [f64; 2]) -> [f64; 2] {
        let forward = harmonics([
            [1.0 / 2.0, -2.0 / 3.0, 5.0 / 16.0, 41.0 / 180.0],
            [0.0, 13.0 / 48.0, -3.0 / 5.0, 557.0 / 1440.0],
            [0.0, 0.0, 61.0 / 240.0, -103.0 / 140.0],
            [0.0, 0.0, 0.0, 49_561.0 / 161_280.0],
        ]);
        let e = (F * (2.0 - F)).sqrt();
        let sin = latitude.to_radians().sin();
        // The tangent of the conformal latitude.
        let t = (sin.atanh() - e * (e * sin).atanh()).sinh();
        let (sin, cos) = (longitude - self.meridian).to_radians().sin_cos();
        let sphere = [t.atan2(cos), (sin / t.hypot(cos)).asinh()];
        let [north, east] = krueger(sphere, forward).map(|v| v * RECTIFYING * self.scale);
        [self.false_east + east, self.false_north + north]
    }

    /// The latitude and longitude at a map point.
    pub fn geodetic(&self, [east, north]: [f64; 2]) -> [f64; 2] {
        let inverse = harmonics([
            [-1.0 / 2.0, 2.0 / 3.0, -37.0 / 96.0, 1.0 / 360.0],
            [0.0, -1.0 / 48.0, -1.0 / 15.0, 437.0 / 1440.0],
            [0.0, 0.0, -17.0 / 480.0, 37.0 / 840.0],
            [0.0, 0.0, 0.0, -4397.0 / 161_280.0],
        ]);
        let from_conformal = harmonics([
            [2.0, -2.0 / 3.0, -2.0, 116.0 / 45.0],
            [0.0, 7.0 / 3.0, -8.0 / 5.0, -227.0 / 45.0],
            [0.0, 0.0, 56.0 / 15.0, -136.0 / 35.0],
            [0.0, 0.0, 0.0, 4279.0 / 630.0],
        ]);
        let sphere = [north - self.false_north, east - self.false_east];
        let [north, east] = krueger(sphere.map(|v| v / (RECTIFYING * self.scale)), inverse);
        let conformal = (north.sin() / east.cosh()).asin();
        let [latitude, _] = krueger([conformal, 0.0], from_conformal);
        let longitude = east.sinh().atan2(north.cos());
        [
            latitude.to_degrees(),
            self.meridian + longitude.to_degrees(),
        ]
    }
}
