//! The glare PSF: the Fraunhofer diffraction pattern of a regular polygon diaphragm. Shared by the
//! build script and the output suite.

use std::f64::consts::PI;

/// Blades of the diaphragm the glare is made for.
pub const BLADES: u32 = 6;
/// The reference pixel pitch the glare is made for: a 20.25 mm sensor 2160 pixels high.
pub const REFERENCE_PITCH_UM: f64 = 20250.0 / 2160.0;

/// Half the edges: the opposite ones add the same to the pattern.
const EDGES: usize = BLADES as usize / 2;
const _: () = assert!(BLADES.is_multiple_of(2));

/// The diaphragm: a regular polygon of [`BLADES`] sides with the area of the unit-diameter
/// disc, so its f-number is the disc's.
pub struct Diaphragm {
    /// The first half of them.
    edges: [Edge; EDGES],
    area: f64,
}

struct Edge {
    /// The vector along it.
    along: [f64; 2],
    middle: [f64; 2],
}

/// One coordinate of a frequency, with what it adds to the angles of [`Diaphragm::psf`].
pub struct Axis {
    q: f64,
    /// Per edge, the sine and cosine of the angle across half the edge, then of that to its
    /// middle.
    angles: [[f64; 4]; EDGES],
}

impl Diaphragm {
    pub fn regular() -> Self {
        let n = f64::from(BLADES);
        let area = PI / 4.0;
        let radius = (2.0 * area / (n * (2.0 * PI / n).sin())).sqrt();
        let vertex = |j: usize| {
            let a = 2.0 * PI * j as f64 / n;
            [radius * a.cos(), radius * a.sin()]
        };
        let edges = std::array::from_fn(|j| {
            let (a, b) = (vertex(j), vertex(j + 1));
            Edge {
                along: [b[0] - a[0], b[1] - a[1]],
                middle: [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])],
            }
        });
        Self { edges, area }
    }

    /// Coordinate `c` of a frequency (cycles per diameter, so image radius over $\lambda N$).
    pub fn axis(&self, c: usize, nu: f64) -> Axis {
        let q = 2.0 * PI * nu;
        let angles = std::array::from_fn(|j| {
            let edge = &self.edges[j];
            let (xs, xc) = (0.5 * q * edge.along[c]).sin_cos();
            let (ms, mc) = (q * edge.middle[c]).sin_cos();
            [xs, xc, ms, mc]
        });
        Axis { q, angles }
    }

    /// The point spread function at the frequency of coordinates `x` and `y`:
    /// $\lvert F \rvert^2 / \mathit{area}$, which integrates to 1 over the plane. A grid of
    /// frequencies takes no sine but its axes'.
    pub fn psf(&self, x: &Axis, y: &Axis) -> f64 {
        let q2 = x.q * x.q + y.q * y.q;
        if q2 < 1e-12 {
            return self.area;
        }
        // Divergence theorem: F(q) = i / |q|^2 * sum over edges of (q . n) L e^{-i q . m}
        // sinc(q . d / 2), n the outward normal, m the midpoint, d the edge vector. The opposite
        // edge has -n and -m, which leaves twice the sine of the two exponentials.
        let mut f = 0.0;
        for j in 0..EDGES {
            let d = self.edges[j].along;
            let ([xs, xc, xms, xmc], [ys, yc, yms, ymc]) = (x.angles[j], y.angles[j]);
            // (q . n) L with n L = (d.y, -d.x) for counter-clockwise vertices.
            let qn = x.q * d[1] - y.q * d[0];
            let across = 0.5 * (x.q * d[0] + y.q * d[1]);
            let sinc = if across.abs() < 1e-8 {
                1.0
            } else {
                (xs * yc + xc * ys) / across
            };
            f += 2.0 * qn * sinc * (xms * ymc + xmc * yms);
        }
        f * f / (q2 * q2) / self.area
    }

    /// Unit directions of the diffraction spikes, which run along the edges' normals: one
    /// per blade.
    pub fn spikes(&self) -> Vec<[f64; 2]> {
        let normals = |edge: &Edge| {
            let [dx, dy] = edge.along;
            let len = dx.hypot(dy);
            [1.0, -1.0].map(|s| {
                [s * dy / len, -s * dx / len].map(|c| if c.abs() < 1e-12 { 0.0 } else { c })
            })
        };
        self.edges.iter().flat_map(normals).collect()
    }
}
