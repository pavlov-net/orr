//! The volume, center and moments of a body of even density.

use orr_math::{DMat3, DQuat, DVec3};

/// What a body of one kilogram a cubic meter weighs, and how that is spread.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Solid {
    /// Cubic meters, and so the mass.
    pub(crate) volume: f64,
    /// The center of mass.
    pub(crate) center: DVec3,
    /// The inertia tensor about the center.
    pub(crate) inertia: DMat3,
}

/// The inertia tensor of a mass whose integral of $x x^T$ is `spread`.
fn moments(spread: DMat3) -> DMat3 {
    let trace = spread.x_axis.x + spread.y_axis.y + spread.z_axis.z;
    DMat3::from_diagonal(DVec3::splat(trace)) - spread
}

/// $v v^T$.
fn outer(v: DVec3) -> DMat3 {
    DMat3::from_cols(v * v.x, v * v.y, v * v.z)
}

/// What moving a mass of 1 by `v` adds to its inertia tensor.
pub(crate) fn offset(v: DVec3) -> DMat3 {
    moments(outer(v))
}

impl Solid {
    /// What holds no volume weighs.
    pub(crate) const EMPTY: Self = Self {
        volume: 0.0,
        center: DVec3::ZERO,
        inertia: DMat3::ZERO,
    };

    /// What the closed surface `triangles` holds, counter-clockwise from outside; a surface
    /// inside out holds a negative volume.
    pub(crate) fn of_surface(triangles: impl Iterator<Item = [DVec3; 3]> + Clone) -> Self {
        // Tetrahedra from a point of the surface, whose size the sums then have.
        let Some([origin, ..]) = triangles.clone().next() else {
            return Self::EMPTY;
        };
        let (mut volume, mut first, mut second) = (0.0, DVec3::ZERO, DMat3::ZERO);
        for t in triangles {
            let [a, b, c] = t.map(|p| p - origin);
            let det = a.dot(b.cross(c));
            let sum = a + b + c;
            volume += det / 6.0;
            first += sum * (det / 24.0);
            second += (outer(sum) + outer(a) + outer(b) + outer(c)) * (det / 120.0);
        }
        if volume == 0.0 {
            return Self::EMPTY;
        }
        let center = first / volume;
        Self {
            volume,
            center: origin + center,
            inertia: moments(second - outer(center) * volume),
        }
    }

    pub(crate) fn of_box(half: DVec3) -> Self {
        let volume = 8.0 * half.x * half.y * half.z;
        Self {
            volume,
            center: DVec3::ZERO,
            inertia: moments(DMat3::from_diagonal(half * half * (volume / 3.0))),
        }
    }

    /// The solid of revolution about y whose radius squared `squared` gives, a quadratic between
    /// each two of `heights`, which ascend.
    fn revolved(heights: &[f64], squared: impl Fn(usize, f64) -> f64) -> Self {
        // Three Gauss points integrate the products below, of degree 4, exactly.
        let node = 0.6_f64.sqrt();
        let rule = [(-node, 5.0 / 9.0), (0.0, 8.0 / 9.0), (node, 5.0 / 9.0)];
        // The integrals of r², r² y, r² y² and r⁴ over y.
        let mut sums = [0.0; 4];
        for (k, w) in heights.windows(2).enumerate() {
            let (middle, half) = ((w[0] + w[1]) / 2.0, (w[1] - w[0]) / 2.0);
            for (x, weight) in rule {
                let y = middle + half * x;
                let r = squared(k, y).max(0.0);
                let terms = [r, r * y, r * y * y, r * r];
                for (s, t) in sums.iter_mut().zip(terms) {
                    *s += t * weight * half;
                }
            }
        }
        let pi = std::f64::consts::PI;
        let volume = pi * sums[0];
        if volume <= 0.0 {
            return Self::EMPTY;
        }
        let center = sums[1] / sums[0];
        let across = pi * sums[3] / 4.0;
        let along = pi * sums[2] - volume * center * center;
        Self {
            volume,
            center: DVec3::Y * center,
            inertia: moments(DMat3::from_diagonal(DVec3::new(across, along, across))),
        }
    }

    /// The hull of two balls at `half` up and down the y axis.
    pub(crate) fn of_capsule(half: f64, bottom: f64, top: f64) -> Self {
        if (bottom - top).abs() >= 2.0 * half {
            // One ball holds the other.
            let (y, r) = match bottom > top {
                true => (-half, bottom),
                false => (half, top),
            };
            return Self::revolved(&[y - r, y + r], |_, h| r * r - (h - y) * (h - y));
        }
        // The cone that touches both meets each at `slope` of its radius above its center.
        let slope = (bottom - top) / (2.0 * half);
        let across = (1.0 - slope * slope).sqrt();
        let (low, high) = (bottom * slope - half, top * slope + half);
        Self::revolved(&[-half - bottom, low, high, half + top], |k, y| match k {
            0 => bottom * bottom - (y + half) * (y + half),
            1 => {
                let along = (y - low) / (high - low);
                let r = across * (bottom + (top - bottom) * along);
                r * r
            }
            _ => top * top - (y - half) * (y - half),
        })
    }

    /// The hull of two disks across the y axis at `half` up and down it.
    pub(crate) fn of_cylinder(half: f64, bottom: f64, top: f64) -> Self {
        Self::revolved(&[-half, half], |_, y| {
            let r = bottom + (top - bottom) * (y + half) / (2.0 * half);
            r * r
        })
    }

    pub(crate) fn of_ball(radius: f64) -> Self {
        Self::of_capsule(0.0, radius, radius)
    }

    /// It turned by `rotation`, then moved by `position`.
    pub(crate) fn placed(self, rotation: DQuat, position: DVec3) -> Self {
        let r = DMat3::from_quat(rotation);
        Self {
            volume: self.volume,
            center: rotation * self.center + position,
            inertia: r * self.inertia * r.transpose(),
        }
    }

    /// The same body with its volume, and so its mass, scaled by `by`.
    pub(crate) fn times(self, by: f64) -> Self {
        Self {
            volume: self.volume * by,
            inertia: self.inertia * by,
            ..self
        }
    }

    /// `parts` as one body.
    pub(crate) fn sum(parts: &[Self]) -> Self {
        let volume: f64 = parts.iter().map(|p| p.volume).sum();
        if volume <= 0.0 {
            return Self::EMPTY;
        }
        let center = parts.iter().map(|p| p.center * p.volume).sum::<DVec3>() / volume;
        let mut inertia = DMat3::ZERO;
        for p in parts {
            inertia += p.inertia + offset(p.center - center) * p.volume;
        }
        Self {
            volume,
            center,
            inertia,
        }
    }
}
