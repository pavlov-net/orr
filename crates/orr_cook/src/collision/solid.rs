//! The mass, center and moments of a body of even density.

use orr_math::{DMat3, DQuat, DVec3};

/// What a body weighs, and how that is spread.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Solid {
    /// Of one kilogram a cubic meter, until it is weighed.
    pub(crate) mass: f64,
    /// Of a sheet, which has no volume; 0 for what has one.
    pub(crate) area: f64,
    /// The center of mass, of a sheet that weighs the same everywhere.
    pub(crate) center: DVec3,
    /// The inertia tensor about the center, a kilogram of it.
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
    /// Nothing.
    pub(crate) const EMPTY: Self = Self {
        mass: 0.0,
        area: 0.0,
        center: DVec3::ZERO,
        inertia: DMat3::ZERO,
    };

    /// What the closed surface `triangles` holds, whichever side of them is out. One that holds
    /// no more than the rounding of its points to `f32` can give it, and one of a plane, closed
    /// or not, is a sheet.
    pub(crate) fn of_surface(triangles: impl Iterator<Item = [DVec3; 3]> + Clone) -> Self {
        // Tetrahedra from a point of the surface, whose size the sums then have.
        let Some([origin, ..]) = triangles.clone().next() else {
            return Self::EMPTY;
        };
        let (mut volume, mut first, mut second) = (0.0, DVec3::ZERO, DMat3::ZERO);
        // Of the triangles alone, as a sheet.
        let (mut area, mut middle, mut across) = (0.0, DVec3::ZERO, DMat3::ZERO);
        let mut reach = 0.0_f64;
        for t in triangles {
            reach = t.iter().fold(reach, |r, p| r.max(p.abs().max_element()));
            let [a, b, c] = t.map(|p| p - origin);
            let det = a.dot(b.cross(c));
            let size = (b - a).cross(c - a).length() / 2.0;
            let sum = a + b + c;
            let spread = outer(sum) + outer(a) + outer(b) + outer(c);
            volume += det / 6.0;
            first += sum * (det / 24.0);
            second += spread * (det / 120.0);
            area += size;
            middle += sum * (size / 3.0);
            across += spread * (size / 12.0);
        }
        // A point moves by √3 half steps of the largest coordinate at most, less than one step,
        // and the surface sweeps its area times that.
        let sheet = volume.abs() <= area * reach * f64::from(f32::EPSILON);
        let (all, first, second) = match sheet {
            true => (area, middle, across),
            false => (volume, first, second),
        };
        let center = first / all;
        Self {
            mass: if sheet { 0.0 } else { volume.abs() },
            area: if sheet { area } else { 0.0 },
            center: origin + center,
            inertia: moments(second * (1.0 / all) - outer(center)),
        }
    }

    pub(crate) fn of_box(half: DVec3) -> Self {
        let mass = 8.0 * half.x * half.y * half.z;
        let sides = half.x * half.y + half.y * half.z + half.z * half.x;
        Self {
            mass,
            area: if mass > 0.0 { 0.0 } else { 4.0 * sides },
            center: DVec3::ZERO,
            inertia: moments(DMat3::from_diagonal(half * half / 3.0)),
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
        let [all, first, along, across] = sums;
        if all <= 0.0 {
            return Self::EMPTY;
        }
        let center = first / all;
        let across = across / (4.0 * all);
        let along = along / all - center * center;
        Self {
            mass: std::f64::consts::PI * all,
            area: 0.0,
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
            center: rotation * self.center + position,
            inertia: r * self.inertia * r.transpose(),
            ..self
        }
    }

    /// `parts` as one body, of sheets alone where nothing else weighs.
    pub(crate) fn sum(parts: &[Self]) -> Self {
        let mass: f64 = parts.iter().map(|p| p.mass).sum();
        let area: f64 = parts.iter().map(|p| p.area).sum();
        let share = |p: &Self| match mass > 0.0 {
            true => p.mass / mass,
            false => p.area / area,
        };
        if mass <= 0.0 && area <= 0.0 {
            return Self::EMPTY;
        }
        let center: DVec3 = parts.iter().map(|p| p.center * share(p)).sum();
        let mut inertia = DMat3::ZERO;
        for p in parts {
            inertia += (p.inertia + offset(p.center - center)) * share(p);
        }
        Self {
            mass,
            area,
            center,
            inertia,
        }
    }
}
