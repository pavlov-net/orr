//! Boxes, and the symmetric 3x3 eigen solve the foliage cook's box and plane fits share.

use orr_math::DVec3;

/// The least box around `points`: its corners.
pub(crate) fn bounds(points: impl IntoIterator<Item = DVec3>) -> (DVec3, DVec3) {
    points
        .into_iter()
        .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), p| {
            (lo.min(p), hi.max(p))
        })
}

/// Eigenvectors of a symmetric 3x3 matrix (rows), largest eigenvalue first, by cyclic Jacobi
/// rotations. The vectors form a right-handed orthonormal basis.
pub(crate) fn eigen(mut a: [[f64; 3]; 3]) -> [DVec3; 3] {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        let diag = a[0][0].abs() + a[1][1].abs() + a[2][2].abs();
        if off <= diag * 1e-15 {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q] == 0.0 {
                continue;
            }
            // The rotation that zeroes a[p][q] (Numerical Recipes §11.1).
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = if theta == 0.0 {
                1.0
            } else {
                theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt())
            };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in &mut a {
                let (x, y) = (row[p], row[q]);
                row[p] = c * x - s * y;
                row[q] = s * x + c * y;
            }
            for k in 0..3 {
                let (x, y) = (a[p][k], a[q][k]);
                a[p][k] = c * x - s * y;
                a[q][k] = s * x + c * y;
            }
            for row in &mut v {
                let (x, y) = (row[p], row[q]);
                row[p] = c * x - s * y;
                row[q] = s * x + c * y;
            }
        }
    }
    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| a[j][j].total_cmp(&a[i][i]));
    let col = |i: usize| DVec3::new(v[0][i], v[1][i], v[2][i]);
    let x = col(order[0]);
    let y = col(order[1]);
    [x, y, x.cross(y)]
}

/// The covariance of `points` about `center`, each weighted.
pub(crate) fn covariance(
    points: impl Iterator<Item = (DVec3, f64)>,
    center: DVec3,
) -> [[f64; 3]; 3] {
    let mut c = [[0.0; 3]; 3];
    for (p, w) in points {
        let d = (p - center).to_array();
        for (i, row) in c.iter_mut().enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                *x += w * d[i] * d[j];
            }
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eigen_orders_axes_by_spread() {
        // Spread 9 along (1,1,0)/√2, 4 along z, 1 along (1,-1,0)/√2.
        let a = [[5.0, 4.0, 0.0], [4.0, 5.0, 0.0], [0.0, 0.0, 4.0]];
        let [x, y, z] = eigen(a);
        let h = std::f64::consts::FRAC_1_SQRT_2;
        assert!(
            (x.dot(DVec3::new(h, h, 0.0)).abs() - 1.0).abs() < 1e-12,
            "{x:?}"
        );
        assert!((y.z.abs() - 1.0).abs() < 1e-12, "{y:?}");
        assert!(
            (z.dot(DVec3::new(h, -h, 0.0)).abs() - 1.0).abs() < 1e-12,
            "{z:?}"
        );
    }
}
