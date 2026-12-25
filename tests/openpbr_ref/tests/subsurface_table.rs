//! Regenerates orr_lighting's `src/subsurface_table.rs`: what a subsurface walk stopped at its
//! step cap would yet carry out of a semi-infinite slab, per unit throughput, from the scatter it
//! stopped at. A walk's future in a slab depends only on the scatter's depth and the direction it
//! reached the scatter along, so the table holds the natural log of that share by surface IOR,
//! anisotropy, van de Hulst's `s = sqrt((1 - albedo) / (1 - g albedo))`, transport depth
//! (`depth (1 - g albedo)` mean free paths) and the direction's cosine to the outward normal,
//! cosine fastest. Deep down the share falls as `exp(-sqrt(3) s depth)` in those units, so its log
//! is near bilinear in `s` and depth, and past the last depth it goes on along its last slope.
//!
//! It is solved, not sampled: adding-doubling over discrete ordinates (Gauss nodes on each
//! hemisphere, split at the critical cosine where the surface reflects everything), from a layer
//! thin enough that one scatter in it is exact to first order, doubled to every depth and to a
//! half space. A walk at depth `d` scatters into the ordinates by Henyey-Greenstein; what goes up
//! crosses the layer above it and leaves through the surface, which reflects by Fresnel, and the
//! half space below sends back what goes down. Also the extrapolation distance of each IOR's
//! surface, by the diffusion boundary condition from its Fresnel reflectance, for the curvature
//! factor that bends the half space's share to a sphere's.
//!
//! orr_lighting builds unoptimized, so the solver lives in this optimized test crate.

use std::f64::consts::PI;

use openpbr_ref::in_parallel;
use openpbr_ref::walk::fresnel;
use std::fmt::Write as _;

const IORS: usize = 5;
/// The IOR axis spans 1 - 1/ior^2 evenly from 0 to `IOR_SHARE_MAX`.
const IOR_SHARE_MAX: f64 = 0.8;
const ANISOTROPIES: usize = 9;
/// The anisotropy axis spans -`G_MAX` to `G_MAX`, evenly in atanh(g).
const G_MAX: f64 = 0.95;
/// Van de Hulst's `s`, evenly from 0 to 1.
const ALBEDOS: usize = 9;
/// Transport depth index `k` holds `2^(k / 2) - 1`.
const DEPTHS: usize = 13;
/// Cosines evenly from -1 to 1.
const COSINES: usize = 9;

/// Ordinates per hemisphere.
const ORDINATES: usize = 48;
/// Optical thickness of the layer the doubling starts from, in mean free paths.
const THIN: f64 = 1.0 / (1u64 << 30) as f64;
/// Doublings of the thin layer to the half space: about 2^32 mean free paths.
const DOUBLINGS: usize = 62;
/// Points of the azimuth integral of the phase function, over half a turn.
const AZIMUTHS: usize = 2048;

/// IOR index `e`, against the outside's.
fn ior(e: usize) -> f64 {
    (1.0 - IOR_SHARE_MAX * e as f64 / (IORS - 1) as f64)
        .sqrt()
        .recip()
}

/// Anisotropy index `j` holds tanh(x) for x from -atanh(`G_MAX`) to atanh(`G_MAX`).
fn anisotropy(j: usize) -> f64 {
    let x = G_MAX.atanh();
    (-x + 2.0 * x * j as f64 / (ANISOTROPIES - 1) as f64).tanh()
}

/// The single-scattering albedo of `s` index `i` at anisotropy `g`.
fn albedo(i: usize, g: f64) -> f64 {
    let s = i as f64 / (ALBEDOS - 1) as f64;
    (1.0 - s * s) / (1.0 - g * s * s)
}

/// Transport depth index `k`.
fn depth(k: usize) -> f64 {
    2f64.powf(k as f64 / 2.0) - 1.0
}

fn cosine(m: usize) -> f64 {
    -1.0 + 2.0 * m as f64 / (COSINES - 1) as f64
}

/// Fresnel reflectance from inside a medium of `ior` at cosine `c` to the surface.
fn reflectance(ior: f64, c: f64) -> f64 {
    fresnel(1.0 / ior, c)
}

/// Gauss-Legendre nodes and weights on (-1, 1).
fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let mut z = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            loop {
                let (mut p1, mut p2) = (1.0, 0.0);
                for j in 0..n {
                    let p3 = p2;
                    p2 = p1;
                    p1 = ((2 * j + 1) as f64 * z * p2 - j as f64 * p3) / (j + 1) as f64;
                }
                let dp = n as f64 * (z * p1 - p2) / (z * z - 1.0);
                let last = z;
                z -= p1 / dp;
                if (z - last).abs() < 1e-15 {
                    return (z, 2.0 / ((1.0 - z * z) * dp * dp));
                }
            }
        })
        .collect()
}

/// Henyey-Greenstein `g` from cosine `c1` to cosine `c2`, integrated over the azimuth: a density
/// over `c2`.
fn phase(g: f64, c1: f64, c2: f64, azimuths: &[f64]) -> f64 {
    let sines = ((1.0 - c1 * c1).max(0.0) * (1.0 - c2 * c2).max(0.0)).sqrt();
    let sum: f64 = azimuths
        .iter()
        .map(|cos| {
            let x = 1.0 + g * g - 2.0 * g * (c1 * c2 + sines * cos);
            (1.0 - g * g) / (4.0 * PI * x * x.sqrt())
        })
        .sum();
    2.0 * PI * sum / AZIMUTHS as f64
}

/// A square matrix, row major.
#[derive(Clone)]
struct Matrix {
    n: usize,
    v: Vec<f64>,
}

impl Matrix {
    fn zero(n: usize) -> Self {
        Self {
            n,
            v: vec![0.0; n * n],
        }
    }

    fn identity(n: usize) -> Self {
        let mut m = Self::zero(n);
        for i in 0..n {
            m.v[i * n + i] = 1.0;
        }
        m
    }

    fn at(&self, i: usize, j: usize) -> f64 {
        self.v[i * self.n + j]
    }

    fn mul(&self, b: &Matrix) -> Matrix {
        let n = self.n;
        let mut c = Matrix::zero(n);
        for i in 0..n {
            for k in 0..n {
                let a = self.v[i * n + k];
                let row = &b.v[k * n..k * n + n];
                for (c, b) in c.v[i * n..i * n + n].iter_mut().zip(row) {
                    *c += a * b;
                }
            }
        }
        c
    }

    fn add(&self, b: &Matrix) -> Matrix {
        Matrix {
            n: self.n,
            v: self.v.iter().zip(&b.v).map(|(a, b)| a + b).collect(),
        }
    }

    /// Columns scaled by `d`: `self diag(d)`.
    fn scaled(&self, d: &[f64]) -> Matrix {
        let mut m = self.clone();
        for (i, v) in m.v.iter_mut().enumerate() {
            *v *= d[i % self.n];
        }
        m
    }

    /// `(I - self)^-1 b`, by elimination with partial pivoting.
    fn solve_complement(&self, b: &Matrix) -> Matrix {
        let n = self.n;
        let mut l: Vec<f64> = self.v.iter().map(|v| -v).collect();
        for i in 0..n {
            l[i * n + i] += 1.0;
        }
        let mut r = b.v.clone();
        for c in 0..n {
            let p = (c..n)
                .max_by(|&a, &b| l[a * n + c].abs().total_cmp(&l[b * n + c].abs()))
                .unwrap();
            for j in 0..n {
                l.swap(c * n + j, p * n + j);
                r.swap(c * n + j, p * n + j);
            }
            let d = l[c * n + c];
            for i in c + 1..n {
                let f = l[i * n + c] / d;
                for j in c..n {
                    l[i * n + j] -= f * l[c * n + j];
                }
                for j in 0..n {
                    r[i * n + j] -= f * r[c * n + j];
                }
            }
        }
        for c in (0..n).rev() {
            let d = l[c * n + c];
            for j in 0..n {
                r[c * n + j] /= d;
            }
            for i in 0..c {
                let f = l[i * n + c];
                for j in 0..n {
                    r[i * n + j] -= f * r[c * n + j];
                }
            }
        }
        Matrix { n, v: r }
    }

    fn transposed(&self) -> Matrix {
        let n = self.n;
        Matrix {
            n,
            v: (0..n * n).map(|k| self.v[(k % n) * n + k / n]).collect(),
        }
    }
}

/// A homogeneous layer: of walks entering it along ordinate `j` (into it, from either side, which
/// are alike), the share that leaves back the way it came along ordinate `i` (`r`) and through
/// the far side (`t`).
#[derive(Clone)]
struct Layer {
    r: Matrix,
    t: Matrix,
}

impl Layer {
    /// `self` above `below`, which is of the same medium.
    fn over(&self, below: &Layer) -> Layer {
        // Into the interface going down, from what enters the top.
        let down = self.r.mul(&below.r).solve_complement(&self.t);
        Layer {
            r: self.r.add(&self.t.mul(&below.r).mul(&down)),
            t: below.t.mul(&down),
        }
    }
}

/// The medium of one table row, discretized.
struct Slab {
    /// Ordinate cosines and weights on one hemisphere.
    mu: Vec<f64>,
    w: Vec<f64>,
    g: f64,
    /// The cosines of the azimuth integral's points.
    azimuths: Vec<f64>,
    /// The surface's Fresnel reflectance along each ordinate from inside.
    fresnel: Vec<f64>,
    /// Layers of `THIN` mean free paths doubled `k` times.
    doubled: Vec<Layer>,
}

impl Slab {
    fn new(ior: f64, g: f64, albedo: f64) -> Self {
        let critical = if ior > 1.0 {
            (1.0 - 1.0 / (ior * ior)).sqrt()
        } else {
            0.0
        };
        let spans: &[(f64, f64, usize)] = if critical > 0.0 {
            &[
                (0.0, critical, ORDINATES / 2),
                (critical, 1.0, ORDINATES - ORDINATES / 2),
            ]
        } else {
            &[(0.0, 1.0, ORDINATES)]
        };
        let (mut mu, mut w) = (Vec::new(), Vec::new());
        for &(lo, hi, n) in spans {
            for (x, wx) in gauss_legendre(n) {
                mu.push(lo + (hi - lo) * 0.5 * (x + 1.0));
                w.push((hi - lo) * 0.5 * wx);
            }
        }
        let fresnel = mu.iter().map(|&c| reflectance(ior, c)).collect();
        let mut slab = Self {
            mu,
            w,
            g,
            azimuths: (0..AZIMUTHS)
                .map(|k| (PI * (k as f64 + 0.5) / AZIMUTHS as f64).cos())
                .collect(),
            fresnel,
            doubled: Vec::new(),
        };
        let n = ORDINATES;
        let (mut r, mut t) = (Matrix::zero(n), Matrix::zero(n));
        for j in 0..n {
            let (on, back) = slab.scatter(slab.mu[j]);
            let collided = -(-THIN / slab.mu[j]).exp_m1();
            let uncollided = 1.0 - collided;
            let scattered = collided * albedo;
            for i in 0..n {
                r.v[i * n + j] = scattered * back[i];
                t.v[i * n + j] = scattered * on[i];
            }
            t.v[j * n + j] += uncollided;
        }
        slab.doubled.push(Layer { r, t });
        for _ in 0..DOUBLINGS {
            let l = slab.doubled.last().unwrap();
            let twice = l.over(l);
            slab.doubled.push(twice);
        }
        slab
    }

    /// Where a walk that reached a scatter along cosine `c` (up positive) goes next: its shares
    /// along each ordinate up and down, which sum to 1.
    fn scatter(&self, c: f64) -> (Vec<f64>, Vec<f64>) {
        let up: Vec<f64> = (0..ORDINATES)
            .map(|i| phase(self.g, c, self.mu[i], &self.azimuths) * self.w[i])
            .collect();
        let down: Vec<f64> = (0..ORDINATES)
            .map(|i| phase(self.g, c, -self.mu[i], &self.azimuths) * self.w[i])
            .collect();
        let sum: f64 = up.iter().chain(&down).sum();
        (
            up.iter().map(|v| v / sum).collect(),
            down.iter().map(|v| v / sum).collect(),
        )
    }

    /// The layer `thickness` mean free paths thick, from the doubled ones.
    fn layer(&self, thickness: f64) -> Layer {
        let n = ORDINATES;
        let mut units = (thickness / THIN).round() as u128;
        let mut layer = Layer {
            r: Matrix::zero(n),
            t: Matrix::identity(n),
        };
        for d in &self.doubled {
            if units & 1 == 1 {
                layer = layer.over(d);
            }
            units >>= 1;
        }
        layer
    }

    /// The share that leaves through the surface of a walk scattering at each of `depths` mean
    /// free paths, having reached it along each of `cosines`: `[depth][cosine]`.
    fn shares(&self, depths: &[f64], cosines: &[f64]) -> Vec<f64> {
        let n = ORDINATES;
        let below = &self.doubled.last().unwrap().r;
        let transmit: Vec<f64> = self.fresnel.iter().map(|f| 1.0 - f).collect();
        let scatters: Vec<_> = cosines.iter().map(|&c| self.scatter(c)).collect();
        let mut out = Vec::new();
        for &d in depths {
            let Layer { r, t } = self.layer(d);
            // Up-going just below the surface, from what enters the layer from below: the
            // surface reflects some back down, which the layer sends up again.
            let up = r.scaled(&self.fresnel).solve_complement(&t);
            let above_r = r.add(&t.scaled(&self.fresnel).mul(&up));
            // What leaves through the surface per walk going up from the interface; what the
            // half space below returns, which goes up again.
            let leaves: Vec<f64> = (0..n)
                .map(|j| (0..n).map(|i| transmit[i] * up.at(i, j)).sum())
                .collect();
            let bounce = below.mul(&above_r);
            // Row vector `leaves (I - bounce)^-1` through the transposed system, `leaves` its first
            // column.
            let mut leaves_m = Matrix::zero(n);
            for (i, &l) in leaves.iter().enumerate() {
                leaves_m.v[i * n] = l;
            }
            let rt = bounce.transposed().solve_complement(&leaves_m);
            let from_up: Vec<f64> = (0..n).map(|i| rt.at(i, 0)).collect();
            let from_down: Vec<f64> = (0..n)
                .map(|j| (0..n).map(|i| from_up[i] * below.at(i, j)).sum())
                .collect();
            for (up, down) in &scatters {
                let s: f64 = up.iter().zip(&from_up).map(|(a, b)| a * b).sum::<f64>()
                    + down.iter().zip(&from_down).map(|(a, b)| a * b).sum::<f64>();
                out.push(s);
            }
        }
        out
    }
}

/// The diffusion extrapolation distance of a surface of `ior` against the outside's, in
/// transport mean free paths: `2 A / 3`, `A = (1 + F) / (1 - F)` for its internal diffuse
/// reflectance `F`.
fn extrapolation(ior: f64) -> f64 {
    let n = 4096u32;
    let f: f64 = (0..n)
        .map(|k| {
            let c = (f64::from(k) + 0.5) / f64::from(n);
            2.0 * c * reflectance(ior, c)
        })
        .sum::<f64>()
        / f64::from(n);
    2.0 / 3.0 * (1.0 + f) / (1.0 - f)
}

/// The log shares of one IOR, anisotropy and albedo index, `DEPTHS` x `COSINES`.
fn shares(e: usize, j: usize, i: usize) -> Vec<f32> {
    // Nothing is absorbed: every walk leaves.
    if i == 0 {
        return vec![0.0; DEPTHS * COSINES];
    }
    let g = anisotropy(j);
    let a = albedo(i, g);
    let depths: Vec<f64> = (0..DEPTHS).map(|k| depth(k) / (1.0 - g * a)).collect();
    let cosines: Vec<f64> = (0..COSINES).map(cosine).collect();
    Slab::new(ior(e), g, a)
        .shares(&depths, &cosines)
        .into_iter()
        .map(|s| s.ln() as f32)
        .collect()
}

/// The log shares, `IORS` x `ANISOTROPIES` x `ALBEDOS` x `DEPTHS` x `COSINES`.
fn table() -> Vec<f32> {
    let slabs: Vec<(usize, usize, usize)> = (0..IORS)
        .flat_map(|e| (0..ANISOTROPIES).flat_map(move |j| (0..ALBEDOS).map(move |i| (e, j, i))))
        .collect();
    in_parallel(slabs.len(), &|| (), |_, n| {
        let (e, j, i) = slabs[n];
        shares(e, j, i)
    })
    .concat()
}

/// `v` to 5 significant digits.
fn rounded(v: f32) -> f32 {
    format!("{v:.4e}").parse().unwrap()
}

/// The text of `src/subsurface_table.rs`.
fn source() -> String {
    let extrapolations: Vec<String> = (0..IORS)
        .map(|e| format!("{:?}", rounded(extrapolation(ior(e)) as f32)))
        .collect();
    let mut s = format!(
        "//! What a subsurface walk stopped at its step cap would yet carry out of a semi-infinite slab,
//! per unit throughput, from the scatter it stopped at: the natural log of that share by surface
//! IOR, anisotropy, van de Hulst's `s`, transport depth and the cosine of the direction the walk
//! reached the scatter along, cosine fastest, one row per IOR, anisotropy, `s` and depth; and
//! each IOR's diffusion extrapolation distance in transport mean free paths. `subsurface.slang`
//! gives the axes.
//!
//! Solved by adding-doubling over {ORDINATES} ordinates per hemisphere, rounded to 5 significant
//! digits. openpbr_ref's `tests/subsurface_table.rs` holds the solver and checks this file
//! against it, and `cargo run -p xtask -- regen` rewrites it.

pub(crate) const IORS: u32 = {IORS};
pub(crate) const IOR_SHARE_MAX: f32 = {:?};
pub(crate) const ANISOTROPIES: u32 = {ANISOTROPIES};
pub(crate) const G_MAX: f32 = {:?};
pub(crate) const ALBEDOS: u32 = {ALBEDOS};
pub(crate) const DEPTHS: u32 = {DEPTHS};
pub(crate) const COSINES: u32 = {COSINES};

pub(crate) const EXTRAPOLATIONS: [f32; {IORS}] = [{}];

#[rustfmt::skip]
#[allow(clippy::approx_constant)]
pub(crate) static VALUES: [f32; {}] = [
",
        IOR_SHARE_MAX as f32,
        G_MAX as f32,
        extrapolations.join(", "),
        IORS * ANISOTROPIES * ALBEDOS * DEPTHS * COSINES,
    );
    for row in table().chunks(COSINES) {
        s.push_str("   ");
        for &v in row {
            write!(s, " {:?},", rounded(v)).unwrap();
        }
        s.push('\n');
    }
    s.push_str("];\n");
    s
}

#[path = "../../../crates/orr_lighting/src/subsurface_table.rs"]
mod committed;

/// The committed table's axes and extrapolation distances are the solver's, and so are its values
/// for a forward scattering slab under a surface that reflects past the critical angle, and for a
/// nearly white, backward scattering one whose surface reflects nothing.
#[test]
fn committed_slabs_match_the_solver() {
    assert_eq!(
        [
            committed::IORS,
            committed::ANISOTROPIES,
            committed::ALBEDOS,
            committed::DEPTHS,
            committed::COSINES
        ],
        [IORS, ANISOTROPIES, ALBEDOS, DEPTHS, COSINES].map(|n| n as u32)
    );
    assert_eq!(
        [committed::IOR_SHARE_MAX, committed::G_MAX],
        [IOR_SHARE_MAX as f32, G_MAX as f32]
    );
    assert_eq!(
        committed::EXTRAPOLATIONS,
        std::array::from_fn(|e| rounded(extrapolation(ior(e)) as f32))
    );
    let slabs: Vec<&[f32]> = committed::VALUES.chunks(DEPTHS * COSINES).collect();
    for (e, j, i) in [(IORS - 1, ANISOTROPIES - 1, 4), (0, 0, 1)] {
        let solved: Vec<f32> = shares(e, j, i).into_iter().map(rounded).collect();
        assert_eq!(
            slabs[(e * ANISOTROPIES + j) * ALBEDOS + i],
            solved,
            "IOR {:.3}, anisotropy {:.3}, s {:.3}",
            ior(e),
            anisotropy(j),
            i as f64 / (ALBEDOS - 1) as f64
        );
    }
}

/// `bazelisk test //tests/openpbr_ref:subsurface_table_slow_test` runs these.
mod slow {
    use super::*;

    #[test]
    #[ignore = "slow"]
    fn the_committed_table_matches_the_solver() {
        test_util::dirs::check_or_regen("crates/orr_lighting/src/subsurface_table.rs", &source());
    }
}
