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
    vertices: [[f64; 2]; BLADES as usize],
    /// The vector along each of the first half's edges.
    edges: [[f64; 2]; EDGES],
    area: f64,
}

/// One coordinate of a frequency, with what it adds to the angles of [`Diaphragm::psf`].
#[derive(Clone, Copy)]
pub struct Axis {
    q: f64,
    /// Per edge, the sine and cosine of the angle across half the edge, then of that to its
    /// midpoint.
    angles: [[f64; 4]; EDGES],
}

impl Diaphragm {
    pub fn regular() -> Self {
        let n = f64::from(BLADES);
        let area = PI / 4.0;
        let radius = (2.0 * area / (n * (2.0 * PI / n).sin())).sqrt();
        let vertices: [[f64; 2]; BLADES as usize] = std::array::from_fn(|j| {
            let a = 2.0 * PI * j as f64 / n;
            [radius * a.cos(), radius * a.sin()]
        });
        let edges = std::array::from_fn(|j| [0, 1].map(|c| vertices[j + 1][c] - vertices[j][c]));
        Self {
            vertices,
            edges,
            area,
        }
    }

    /// Coordinate `c` of a frequency (cycles per diameter, so image radius over $\lambda N$).
    pub fn axis(&self, c: usize, nu: f64) -> Axis {
        let q = 2.0 * PI * nu;
        let angles = std::array::from_fn(|j| {
            let middle = 0.5 * (self.vertices[j][c] + self.vertices[j + 1][c]);
            let (across, middle) = (
                (0.5 * q * self.edges[j][c]).sin_cos(),
                (q * middle).sin_cos(),
            );
            [across.0, across.1, middle.0, middle.1]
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
            let d = self.edges[j];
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
    /// per blade for even counts, whose opposite edges share a normal, two for odd.
    pub fn spikes(&self) -> Vec<[f64; 2]> {
        let n = self.vertices.len();
        let mut out: Vec<[f64; 2]> = Vec::new();
        for j in 0..n {
            let a = self.vertices[j];
            let b = self.vertices[(j + 1) % n];
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let len = dx.hypot(dy);
            for s in [1.0, -1.0] {
                let d =
                    [s * dy / len, -s * dx / len].map(|c| if c.abs() < 1e-12 { 0.0 } else { c });
                if !out
                    .iter()
                    .any(|o| (o[0] - d[0]).abs() + (o[1] - d[1]).abs() < 1e-9)
                {
                    out.push(d);
                }
            }
        }
        out
    }
}
