//! The cascade passes against a direct f64 transform of the amplitudes the CPU seeds: every
//! field of level 0 after the GPU has turned the amplitudes over two frames, and every further
//! level against the mean of the texels above it.

use std::f64::consts::TAU;

use orr_scene::testing::assert_clean;
use orr_terrain::ocean::{Cascade, Ocean, Spectrum};
use tests::ocean::{Rig, read};

/// The real field over the tile whose spectrum is `scale(k) H(k)`, `scale` complex, with
/// `H = a(k) + conj(a(-k))`: the sum over the wavenumbers times `exp(i k x)`.
fn field(
    amplitudes: &[[f32; 4]],
    n: usize,
    tile: f64,
    scale: impl Fn([f64; 2], f64) -> [f64; 2],
) -> Vec<f64> {
    let dk = TAU / tile;
    let signed = |i: usize| i as f64 - if i < n / 2 { 0.0 } else { n as f64 };
    let mul = |a: [f64; 2], b: [f64; 2]| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
    let turn = |i: usize| {
        let (s, c) = (TAU * (i % n) as f64 / n as f64).sin_cos();
        [c, s]
    };
    let mut spectrum = vec![[0.0f64; 2]; n * n];
    for j in 0..n {
        for i in 0..n {
            let a = amplitudes[j * n + i];
            let m = amplitudes[((n - j) % n) * n + (n - i) % n];
            let h = [
                f64::from(a[0]) + f64::from(m[0]),
                f64::from(a[1]) - f64::from(m[1]),
            ];
            spectrum[j * n + i] = mul(scale([signed(i) * dk, signed(j) * dk], f64::from(a[3])), h);
        }
    }
    // Rows, then columns.
    let mut rows = vec![[0.0f64; 2]; n * n];
    for j in 0..n {
        for x in 0..n {
            let mut sum = [0.0; 2];
            for i in 0..n {
                let v = mul(spectrum[j * n + i], turn(i * x));
                sum = [sum[0] + v[0], sum[1] + v[1]];
            }
            rows[j * n + x] = sum;
        }
    }
    let mut out = vec![0.0; n * n];
    for z in 0..n {
        for x in 0..n {
            let mut sum = [0.0; 2];
            for j in 0..n {
                let v = mul(rows[j * n + x], turn(j * z));
                sum = [sum[0] + v[0], sum[1] + v[1]];
            }
            assert!(
                sum[1].abs() <= 1e-9 * (1.0 + sum[0].abs()),
                "the field is real"
            );
            out[z * n + x] = sum[0];
        }
    }
    out
}

/// Fails where channel `channel` of `got` is further than `tolerance` of the largest value of
/// `want` from it.
fn compare(name: &str, got: &[f32], channels: usize, channel: usize, want: &[f64], tolerance: f64) {
    let top = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(top > 0.0, "{name} is empty");
    for (i, w) in want.iter().enumerate() {
        let g = f64::from(got[i * channels + channel]);
        assert!(
            (g - w).abs() <= tolerance * top,
            "{name} texel {i}: {g}, want {w} (largest {top})"
        );
    }
}

#[test]
fn cascades_match_a_direct_transform_of_their_amplitudes() {
    let choppiness = 0.8;
    let ocean = Ocean {
        spectrum: Spectrum {
            wind_direction: 0.6,
            swell: 0.5,
            // Shallow for the longest waves, so their orbits are wider than they are tall.
            depth: 4.0,
            ..Spectrum::default()
        },
        cascades: vec![
            Cascade {
                size: 32,
                tile: 60.0,
                band: [0.0, 0.8],
            },
            // Seven levels: the mip kernel's second dispatch writes the last.
            Cascade {
                size: 64,
                tile: 25.0,
                band: [0.8, f32::INFINITY],
            },
        ],
        choppiness,
        ..Ocean::default()
    };
    let mut rig = Rig::new(&ocean);
    rig.ocean.seek(1000.0);
    for _ in 0..3 {
        rig.frame(0.25);
    }
    assert_eq!(rig.ocean.time(), 1000.75);

    for (index, cascade) in ocean.cascades.iter().enumerate() {
        let n = cascade.size as usize;
        let a = ocean.amplitudes(index, 1000.75);
        let f = |scale: &dyn Fn([f64; 2], f64) -> [f64; 2]| {
            field(&a, n, f64::from(cascade.tile), scale)
        };
        // Per wavenumber k and orbit ratio r, with u = r k / |k|.
        let unit = |k: [f64; 2], r: f64| {
            let len = k[0].hypot(k[1]);
            if len > 0.0 {
                [k[0] * r / len, k[1] * r / len]
            } else {
                [0.0; 2]
            }
        };
        let height = f(&|_, _| [1.0, 0.0]);
        let dx = f(&|k, r| [0.0, unit(k, r)[0]]);
        let dz = f(&|k, r| [0.0, unit(k, r)[1]]);
        let slope_x = f(&|k, _| [0.0, k[0]]);
        let slope_z = f(&|k, _| [0.0, k[1]]);
        let jxx = f(&|k, r| [-k[0] * unit(k, r)[0], 0.0]);
        let jzz = f(&|k, r| [-k[1] * unit(k, r)[1], 0.0]);
        let jxz = f(&|k, r| [-k[0] * unit(k, r)[1], 0.0]);
        let c = f64::from(choppiness);
        let fold: Vec<f64> = (0..n * n)
            .map(|i| c * (jxx[i] + jzz[i]) + c * c * (jxx[i] * jzz[i] - jxz[i] * jxz[i]))
            .collect();
        let fold2: Vec<f64> = fold.iter().map(|m| m * m).collect();

        let [displacement, gradient, moments] = rig.ocean.textures(index);
        let d = read(displacement, 0, 4);
        let g = read(gradient, 0, 4);
        let m = read(moments, 0, 2);
        let name = |field: &str| format!("cascade {index} {field}");
        // Single precision through two frames of turning and a transform.
        compare(&name("displacement x"), &d, 4, 0, &dx, 1e-4);
        compare(&name("height"), &d, 4, 1, &height, 1e-4);
        compare(&name("displacement z"), &d, 4, 2, &dz, 1e-4);
        compare(&name("dDx/dz"), &d, 4, 3, &jxz, 1e-4);
        // Half floats hold 11 bits.
        compare(&name("slope x"), &g, 4, 0, &slope_x, 1e-3);
        compare(&name("slope z"), &g, 4, 1, &slope_z, 1e-3);
        compare(&name("dDx/dx"), &g, 4, 2, &jxx, 1e-3);
        compare(&name("dDz/dz"), &g, 4, 3, &jzz, 1e-3);
        compare(&name("fold"), &m, 2, 0, &fold, 2e-3);
        compare(&name("fold squared"), &m, 2, 1, &fold2, 2e-3);

        // Each further level is the mean of the 2 x 2 texels above it.
        for (texture, channels, tolerance) in [
            (displacement, 4, 1e-5),
            (gradient, 4, 1e-3),
            (moments, 2, 1e-3),
        ] {
            let mut above = read(texture, 0, channels);
            for level in 1..=cascade.size.trailing_zeros() {
                let size = (cascade.size >> level) as usize;
                let got = read(texture, level, channels);
                for channel in 0..channels {
                    let want: Vec<f64> = (0..size * size)
                        .map(|i| {
                            let (x, y) = (2 * (i % size), 2 * (i / size));
                            let at = |x: usize, y: usize| {
                                f64::from(above[(y * 2 * size + x) * channels + channel])
                            };
                            0.25 * (at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1))
                        })
                        .collect();
                    // Against the level's own range would fail where a mean nears 0.
                    let top = above.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    for (i, w) in want.iter().enumerate() {
                        let v = f64::from(got[i * channels + channel]);
                        assert!(
                            (v - w).abs() <= tolerance * f64::from(top),
                            "cascade {index} level {level} channel {channel} texel {i}: {v}, want {w}"
                        );
                    }
                }
                above = got;
            }
        }
    }
    assert_clean();
}
