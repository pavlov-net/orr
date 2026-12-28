//! The matrix-operator solution of one slab.
//!
//! Directions are those a viewer looks along, so light traveling down is seen looking up. Within
//! mode $m$ of the azimuthal series, radiance is a column over the quadrature's zenith cosines of
//! one hemisphere, and a layer is its reflection and transmission of such columns and of the
//! suns' beams. A uniform slab treats both of its sides alike.

use std::f64::consts::PI;

use super::Droplets;

/// Quadrature cosines per hemisphere.
const STREAMS: usize = 16;
/// Terms of the phase function's Legendre series.
const ORDERS: usize = 2 * STREAMS;
/// The optical depth under which a layer scatters light once.
const THIN: f64 = 1e-8;

/// One slab at the levels, suns and views it was solved for.
pub(super) struct Solution {
    /// The source of sunlight scattered before, per level, sun and view: one coefficient per mode.
    pub sun: Vec<Vec<f64>>,
    /// The source of a unit sky, per level and view.
    pub sky: Vec<f64>,
    /// Reflectance and transmittance per sun.
    pub flux: Vec<[f64; 2]>,
    /// The reflectance of diffuse light.
    pub diffuse: f64,
}

/// Solves the slab with `above[i]` of optical depth over level `i`: ascending from 0 to the
/// slab's whole depth, and symmetric about its middle.
pub(super) fn solve(
    droplets: &Droplets,
    above: &[f64],
    mu_sun: &[f64],
    mu_view: &[f64],
    modes: usize,
) -> Solution {
    let (levels, suns, views) = (above.len(), mu_sun.len(), mu_view.len());
    let total = above[levels - 1];
    let (nodes, weights) = gauss_legendre(STREAMS, 0.0, 1.0);
    let moments = moments(droplets);
    let mut out = Solution {
        sun: vec![vec![0.0; modes]; levels * suns * views],
        sky: vec![0.0; levels * views],
        flux: Vec::with_capacity(suns),
        diffuse: 0.0,
    };
    let beam = |depth: f64| -> Vec<f64> { mu_sun.iter().map(|mu| (-depth / mu).exp()).collect() };
    for m in 0..modes {
        let quadrature = Legendre::new(m, &nodes);
        let scatter = Scatter {
            m,
            albedo: droplets.broad_albedo,
            moments: &moments,
            nodes: &nodes,
            weights: &weights,
            quadrature: &quadrature,
            suns: mu_sun,
            sun: Legendre::new(m, mu_sun),
        };

        // The slab over each level, and by symmetry the one under the level opposite.
        let steps: Vec<Layer> = (0..levels / 2)
            .map(|i| scatter.layer(above[i + 1] - above[i]))
            .collect();
        let mut over = vec![Layer::empty(suns)];
        for i in 0..levels - 1 {
            let next = over[i].over(&steps[i.min(levels - 2 - i)], &beam(above[i]));
            over.push(next);
        }

        // The rows that scatter radiance at the quadrature's cosines, seen looking up and down,
        // into each view.
        let view = Legendre::new(m, mu_view);
        let into: Vec<[Vec<f64>; 2]> = (0..views)
            .map(|v| {
                [false, true].map(|flip| {
                    (0..STREAMS)
                        .map(|j| {
                            0.5 * droplets.broad_albedo
                                * weights[j]
                                * scatter.phase(&view, v, &quadrature, j, flip)
                        })
                        .collect()
                })
            })
            .collect();
        for (level, &depth) in above.iter().enumerate() {
            let (upper, lower) = (&over[level], &over[levels - 1 - level]);
            let [mut up, mut down] = upper.between(lower, &beam(depth));
            for sun in 0..suns {
                for (v, into) in into.iter().enumerate() {
                    out.sun[(level * suns + sun) * views + v][m] = (0..STREAMS)
                        .map(|j| into[0][j] * up.at(j, sun) + into[1][j] * down.at(j, sun))
                        .sum();
                }
            }
            if m == 0 {
                up = upper.transmission.mul(&Matrix::filled(STREAMS, 1, 1.0));
                up = upper.interreflection(lower).solve(up);
                down = lower.reflection.mul(&up);
                for (v, into) in into.iter().enumerate() {
                    out.sky[level * views + v] = (0..STREAMS)
                        .map(|j| into[0][j] * up.at(j, 0) + into[1][j] * down.at(j, 0))
                        .sum();
                }
            }
        }
        if m == 0 {
            let slab = &over[levels - 1];
            let flux = |column: &Matrix, j: usize| -> f64 {
                (0..STREAMS)
                    .map(|i| 2.0 * PI * weights[i] * nodes[i] * column.at(i, j))
                    .sum()
            };
            let direct = beam(total);
            out.flux = (0..suns)
                .map(|s| {
                    [
                        flux(&slab.sun_reflection, s) / mu_sun[s],
                        flux(&slab.sun_transmission, s) / mu_sun[s] + direct[s],
                    ]
                })
                .collect();
            let lit = slab.reflection.mul(&Matrix::filled(STREAMS, 1, 1.0));
            out.diffuse = flux(&lit, 0) / PI;
        }
    }
    out
}

/// The source of a unit sky in a slab too thin to change it, looking along zenith cosine `mu`.
pub(super) fn hemisphere(droplets: &Droplets, mu: f64) -> f64 {
    let moments = moments(droplets);
    let (nodes, weights) = gauss_legendre(STREAMS, 0.0, 1.0);
    let (view, quadrature) = (Legendre::new(0, &[mu]), Legendre::new(0, &nodes));
    let series = |j: usize| -> f64 {
        (0..ORDERS)
            .map(|l| moments[l] * view.at(l, 0) * quadrature.at(l, j))
            .sum()
    };
    0.5 * droplets.broad_albedo * (0..STREAMS).map(|j| weights[j] * series(j)).sum::<f64>()
}

/// $(2l + 1) \chi_l$ for the broad phase function's Legendre moments $\chi_l$.
fn moments(droplets: &Droplets) -> [f64; ORDERS] {
    let (nodes, weights) = gauss_legendre(4 * ORDERS, -1.0, 1.0);
    let series = Legendre::new(0, &nodes);
    std::array::from_fn(|l| {
        let sum: f64 = (0..nodes.len())
            .map(|i| weights[i] * droplets.phase(nodes[i]) * series.at(l, i))
            .sum();
        2.0 * PI * (2 * l + 1) as f64 * sum
    })
}

/// How a layer of the medium scatters mode `m` once.
struct Scatter<'a> {
    m: usize,
    albedo: f64,
    moments: &'a [f64; ORDERS],
    nodes: &'a [f64],
    weights: &'a [f64],
    quadrature: &'a Legendre,
    suns: &'a [f64],
    sun: Legendre,
}

impl Scatter<'_> {
    /// Mode `m` of the phase function between cosine `i` of `a`, negated with `flip`, and cosine
    /// `j` of `b`.
    fn phase(&self, a: &Legendre, i: usize, b: &Legendre, j: usize, flip: bool) -> f64 {
        (self.m..ORDERS)
            .map(|l| {
                let term = self.moments[l] * a.at(l, i) * b.at(l, j);
                if flip && (l + self.m) % 2 == 1 {
                    -term
                } else {
                    term
                }
            })
            .sum()
    }

    /// A layer of any depth, doubled up from a thin one.
    fn layer(&self, depth: f64) -> Layer {
        let doublings = (depth / THIN).log2().ceil().max(0.0) as i32;
        let mut depth = depth * 0.5f64.powi(doublings);
        let mut layer = self.thin(depth);
        for _ in 0..doublings {
            let beam: Vec<f64> = self.suns.iter().map(|mu| (-depth / mu).exp()).collect();
            layer = layer.over(&layer, &beam);
            depth *= 2.0;
        }
        layer
    }

    fn thin(&self, depth: f64) -> Layer {
        // The light of a beam at cosine `b` that one scattering sends out at cosine `a`: back
        // through the side it came from, and on through the other.
        let back = |a: f64, b: f64| -(-depth * (1.0 / a + 1.0 / b)).exp_m1() / (1.0 + a / b);
        let on = |a: f64, b: f64| {
            let rate = 1.0 / a - 1.0 / b;
            let length = if rate == 0.0 {
                depth
            } else {
                -(-depth * rate).exp_m1() / rate
            };
            (-depth / b).exp() * length / a
        };
        let entry = |a: usize, b: f64, phase: f64, f: &dyn Fn(f64, f64) -> f64| {
            self.albedo * phase * f(self.nodes[a], b)
        };
        let diffuse = |flip: bool, f: &dyn Fn(f64, f64) -> f64| {
            Matrix::new(STREAMS, STREAMS, |i, j| {
                let phase = self.phase(self.quadrature, i, self.quadrature, j, flip);
                0.5 * self.weights[j] * entry(i, self.nodes[j], phase, f)
            })
        };
        let share = if self.m == 0 { 1.0 } else { 2.0 } / (4.0 * PI);
        let sunlit = |flip: bool, f: &dyn Fn(f64, f64) -> f64| {
            Matrix::new(STREAMS, self.suns.len(), |i, j| {
                let phase = self.phase(self.quadrature, i, &self.sun, j, flip);
                share * entry(i, self.suns[j], phase, f)
            })
        };
        let mut transmission = diffuse(false, &on);
        for i in 0..STREAMS {
            transmission.data[i * STREAMS + i] += (-depth / self.nodes[i]).exp();
        }
        Layer {
            reflection: diffuse(true, &back),
            transmission,
            sun_reflection: sunlit(true, &back),
            sun_transmission: sunlit(false, &on),
        }
    }
}

/// A uniform layer's response to radiance at the quadrature's cosines and to suns of unit
/// irradiance facing them. `transmission` includes the light that does not scatter, and
/// `sun_transmission` doesn't.
struct Layer {
    reflection: Matrix,
    transmission: Matrix,
    sun_reflection: Matrix,
    sun_transmission: Matrix,
}

impl Layer {
    fn empty(suns: usize) -> Self {
        Self {
            reflection: Matrix::filled(STREAMS, STREAMS, 0.0),
            transmission: Matrix::new(STREAMS, STREAMS, |i, j| f64::from(u8::from(i == j))),
            sun_reflection: Matrix::filled(STREAMS, suns, 0.0),
            sun_transmission: Matrix::filled(STREAMS, suns, 0.0),
        }
    }

    /// What light between this layer and `lower` loses on a round trip.
    fn interreflection(&self, lower: &Self) -> Matrix {
        let mut round = self.reflection.mul(&lower.reflection);
        for v in &mut round.data {
            *v = -*v;
        }
        for i in 0..STREAMS {
            round.data[i * STREAMS + i] += 1.0;
        }
        round
    }

    /// The suns' scattered light between this layer, which leaves `beam` of each, and `lower`:
    /// seen looking up, and looking down.
    fn between(&self, lower: &Self, beam: &[f64]) -> [Matrix; 2] {
        let direct = lower.sun_reflection.scaled(beam);
        let mut up = self.reflection.mul(&direct);
        up.add(&self.sun_transmission);
        let up = self.interreflection(lower).solve(up);
        let mut down = lower.reflection.mul(&up);
        down.add(&direct);
        [up, down]
    }

    /// The two layers as one, with this one on top.
    fn over(&self, lower: &Self, beam: &[f64]) -> Self {
        let [up, down] = self.between(lower, beam);
        let mut sun_reflection = self.transmission.mul(&down);
        sun_reflection.add(&self.sun_reflection);
        let mut sun_transmission = lower.transmission.mul(&up);
        sun_transmission.add(&lower.sun_transmission.scaled(beam));

        let entering = self.interreflection(lower).solve(self.transmission.clone());
        let mut reflection = self.transmission.mul(&lower.reflection.mul(&entering));
        reflection.add(&self.reflection);
        Self {
            reflection,
            transmission: lower.transmission.mul(&entering),
            sun_reflection,
            sun_transmission,
        }
    }
}

/// A row-major matrix.
#[derive(Clone)]
struct Matrix {
    columns: usize,
    data: Vec<f64>,
}

impl Matrix {
    fn new(rows: usize, columns: usize, f: impl Fn(usize, usize) -> f64) -> Self {
        let data = (0..rows * columns)
            .map(|i| f(i / columns, i % columns))
            .collect();
        Self { columns, data }
    }

    fn filled(rows: usize, columns: usize, value: f64) -> Self {
        Self {
            columns,
            data: vec![value; rows * columns],
        }
    }

    fn at(&self, row: usize, column: usize) -> f64 {
        self.data[row * self.columns + column]
    }

    fn add(&mut self, other: &Self) {
        for (a, b) in self.data.iter_mut().zip(&other.data) {
            *a += b;
        }
    }

    /// Each column times its entry of `scale`.
    fn scaled(&self, scale: &[f64]) -> Self {
        let mut out = self.clone();
        for row in out.data.chunks_exact_mut(self.columns) {
            for (v, s) in row.iter_mut().zip(scale) {
                *v *= s;
            }
        }
        out
    }

    fn mul(&self, other: &Self) -> Self {
        let rows = self.data.len() / self.columns;
        let mut out = Self::filled(rows, other.columns, 0.0);
        for (to, row) in out
            .data
            .chunks_exact_mut(other.columns)
            .zip(self.data.chunks_exact(self.columns))
        {
            for (&a, from) in row.iter().zip(other.data.chunks_exact(other.columns)) {
                for (t, f) in to.iter_mut().zip(from) {
                    *t += a * f;
                }
            }
        }
        out
    }

    /// Solves `self * x = b` by Gaussian elimination. The interreflection matrices it is given
    /// have a spectral radius of the round trip under 1, and need no pivoting.
    fn solve(mut self, mut b: Self) -> Self {
        let (n, k) = (self.columns, b.columns);
        for p in 0..n {
            let (above, below) = self.data.split_at_mut((p + 1) * n);
            let pivot = &above[p * n..];
            let (b_above, b_below) = b.data.split_at_mut((p + 1) * k);
            let b_pivot = &b_above[p * k..];
            for (row, b_row) in below.chunks_exact_mut(n).zip(b_below.chunks_exact_mut(k)) {
                let factor = row[p] / pivot[p];
                for (v, s) in row[p..].iter_mut().zip(&pivot[p..]) {
                    *v -= factor * s;
                }
                for (v, s) in b_row.iter_mut().zip(b_pivot) {
                    *v -= factor * s;
                }
            }
        }
        for p in (0..n).rev() {
            let (above, below) = b.data.split_at_mut((p + 1) * k);
            let row = &mut above[p * k..];
            for (q, solved) in below.chunks_exact(k).enumerate() {
                let factor = self.data[p * n + p + 1 + q];
                for (v, s) in row.iter_mut().zip(solved) {
                    *v -= factor * s;
                }
            }
            let inverse = 1.0 / self.data[p * n + p];
            for v in row {
                *v *= inverse;
            }
        }
        b
    }
}

/// The associated Legendre functions $\sqrt{(l - m)! / (l + m)!}\, P_l^m$ of one $m$ at a list of
/// cosines.
struct Legendre {
    points: usize,
    data: Vec<f64>,
}

impl Legendre {
    fn new(m: usize, points: &[f64]) -> Self {
        let n = points.len();
        let mut data = vec![0.0; ORDERS * n];
        for (i, &x) in points.iter().enumerate() {
            let sine = (1.0 - x * x).max(0.0).sqrt();
            let mut previous = 0.0;
            let mut value = (1..=m).fold(1.0, |v, k| {
                v * sine * ((2 * k - 1) as f64 / (2 * k) as f64).sqrt()
            });
            for l in m..ORDERS {
                data[l * n + i] = value;
                let (lf, mf) = (l as f64, m as f64);
                let next = ((2.0 * lf + 1.0) * x * value - (lf * lf - mf * mf).sqrt() * previous)
                    / ((lf + 1.0).powi(2) - mf * mf).sqrt();
                (previous, value) = (value, next);
            }
        }
        Self { points: n, data }
    }

    fn at(&self, l: usize, point: usize) -> f64 {
        self.data[l * self.points + point]
    }
}

/// The nodes and weights of the `n`-point Gauss-Legendre rule over `from` to `to`.
pub(super) fn gauss_legendre(n: usize, from: f64, to: f64) -> (Vec<f64>, Vec<f64>) {
    let half = 0.5 * (to - from);
    (0..n)
        .map(|i| {
            let mut x = -(PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut slope = 0.0;
            // Newton's steps double the digits of a start good to about three.
            for _ in 0..5 {
                let (mut p0, mut p1) = (1.0, x);
                for k in 2..=n {
                    let k = k as f64;
                    (p0, p1) = (p1, ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k);
                }
                slope = n as f64 * (x * p1 - p0) / (x * x - 1.0);
                x -= p1 / slope;
            }
            let weight = 2.0 / ((1.0 - x * x) * slope * slope);
            (from + half * (x + 1.0), half * weight)
        })
        .unzip()
}

/// `f` of 0 to `n`, on every core.
pub(crate) fn parallel<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let next = AtomicUsize::new(0);
    let mut results: Vec<(usize, T)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads.min(n))
            .map(|_| {
                scope.spawn(|| {
                    std::iter::from_fn(|| Some(next.fetch_add(1, Ordering::Relaxed)))
                        .take_while(|&i| i < n)
                        .map(|i| (i, f(i)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().unwrap())
            .collect()
    });
    results.sort_by_key(|r| r.0);
    results.into_iter().map(|r| r.1).collect()
}
