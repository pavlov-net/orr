//! The Slang transform math against glam: bases, quaternions, normals, scales and inverses.

use orr_math::{Affine3, DMat3, DVec3, Mat3, Quat, Vec3};
use orr_pack::AffineRows;
use shader_math::stats::Rng;
use shader_math::*;

fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
    a.iter()
        .zip(b)
        .all(|(x, y)| (x - y).abs() <= tol * (1.0 + y.abs()))
}

fn rows(m: &Affine3) -> [f32; 12] {
    bytemuck::cast(AffineRows::from(*m).rows)
}

fn random_affine(rng: &mut Rng) -> Affine3 {
    let q = Quat::from_array([
        rng.range(-1.0, 1.0),
        rng.range(-1.0, 1.0),
        rng.range(-1.0, 1.0),
        rng.range(-1.0, 1.0),
    ])
    .normalize();
    let mut scale = Vec3::new(
        rng.range(0.2, 5.0),
        rng.range(0.2, 5.0),
        rng.range(0.2, 5.0),
    );
    if rng.f32() < 0.25 {
        scale.y = -scale.y;
    }
    let t = Vec3::new(
        rng.range(-100.0, 100.0),
        rng.range(-100.0, 100.0),
        rng.range(-100.0, 100.0),
    );
    Affine3::from_scale_rotation_translation(scale, q, t)
}

#[test]
fn orthonormal_basis_is_right_handed_everywhere() {
    let mut rng = Rng::new(10);
    let mut normals: Vec<[f32; 3]> = Vec::from_fn(100_000, |_| rng.unit());
    for z in [-1.0f32, -0.999_999_9, -0.99999, -0.0, 0.0, 1.0] {
        let r = (1.0 - z * z).max(0.0).sqrt();
        normals.push([r, 0.0, z]);
        normals.push([0.0, -r, z]);
    }
    for n in normals {
        let (t, b) = orthonormal_basis(n);
        let (t, b, n) = (Vec3::from(t), Vec3::from(b), Vec3::from(n));
        assert!(
            (t.length() - 1.0).abs() < 1e-5 && (b.length() - 1.0).abs() < 1e-5,
            "{n}: {t} {b}"
        );
        assert!(
            t.dot(b).abs() < 1e-5 && t.dot(n).abs() < 1e-5 && b.dot(n).abs() < 1e-5,
            "{n}: {t} {b}"
        );
        assert!(t.cross(b).distance(n) < 1e-5, "{n}: {t} {b}");
    }
}

#[test]
fn quaternions_and_affines_match_glam() {
    let mut rng = Rng::new(11);
    for _ in 0..20_000 {
        let qa = Quat::from_array([
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        ])
        .normalize();
        let v = Vec3::new(
            rng.range(-10.0, 10.0),
            rng.range(-10.0, 10.0),
            rng.range(-10.0, 10.0),
        );
        assert!(close(
            &quat_to_matrix(qa.to_array()),
            &Mat3::from_quat(qa).transpose().to_cols_array(),
            1e-6
        ));

        let (a, b) = (random_affine(&mut rng), random_affine(&mut rng));
        let (ra, rb) = (rows(&a), rows(&b));
        assert!(close(&affine_mul(ra, rb), &rows(&(a * b)), 1e-5));
        assert!(close(
            &transform_point(ra, v.into()),
            &a.transform_point3(v).to_array(),
            1e-5
        ));
        assert!(close(
            &transform_vector(ra, v.into()),
            &a.transform_vector3(v).to_array(),
            1e-5
        ));
        let n = Vec3::from(rng.unit());
        let want = (a.matrix3.inverse().transpose() * n).normalize();
        assert!(
            close(&transform_normal(ra, n.into()), &want.to_array(), 1e-4),
            "{a:?} {n}"
        );
    }
}

/// A determinant of a small transform underflows, and of a large one overflows, far inside the
/// sizes an instance may have.
#[test]
fn transform_normal_keeps_a_mirror_at_any_size() {
    for s in [1e-30, 1e-16, 1.0, 1e13, 1e30] {
        let mut m = [0.0; 12];
        [m[0], m[5], m[10]] = [-s, s, s];
        let n = transform_normal(m, [1.0, 0.0, 0.0]);
        assert!(close(&n, &[-1.0, 0.0, 0.0], 1e-5), "{s}: {n:?}");
    }
    let mut stretched = [0.0; 12];
    [stretched[0], stretched[5], stretched[10]] = [1e18, 1.0, 1.0];
    let n = transform_normal(stretched, [1.0, 0.0, 0.0]);
    assert!(close(&n, &[1.0, 0.0, 0.0], 1e-5), "{n:?}");
}

/// The largest singular value of `m`, by power iteration on `m^T m`.
fn largest_singular_value(m: DMat3) -> f64 {
    let a: DMat3 = m.transpose() * m;
    let mut v = DVec3::new(0.6, 0.5, 0.62).normalize();
    for _ in 0..1000 {
        v = (a * v).normalize();
    }
    (m * v).length()
}

fn row_major(m: Mat3) -> [f32; 9] {
    m.transpose().to_cols_array()
}

#[test]
fn largest_scale_bounds_the_stretch_of_a_matrix() {
    let mut rng = Rng::new(0x51ea);
    let shear =
        |x: f32, y: f32| Mat3::from_cols(Vec3::X, Vec3::new(x, 1.0, 0.0), Vec3::new(0.0, y, 1.0));
    let mut cases = vec![
        shear(1.0, 0.0),
        shear(4.0, -3.0),
        Mat3::IDENTITY * 1e-25,
        shear(1.0, 1.0) * 1e-25,
        shear(1.0, 1.0) * 1e20,
        Mat3::IDENTITY * 3e38,
    ];
    for _ in 0..1000 {
        let a = random_affine(&mut rng).matrix3;
        cases.push(a * shear(rng.range(-3.0, 3.0), rng.range(-3.0, 3.0)));
    }
    for m in cases {
        let got = f64::from(largest_scale(row_major(m)));
        let want = largest_singular_value(m.as_dmat3());
        assert!(
            got >= want * (1.0 - 1e-5) && got <= want * 1.32,
            "{m}: {got} against {want}"
        );
    }
    assert_eq!(largest_scale([0.0; 9]), 0.0);
    let subnormal = shear(1.0, 1.0) * 1e-40;
    assert!(
        f64::from(largest_scale(row_major(subnormal)))
            >= largest_singular_value(subnormal.as_dmat3())
    );
    // The columns of a copy that does not shear are orthogonal: the bound is the longest.
    for _ in 0..1000 {
        let a = random_affine(&mut rng).matrix3;
        let want = a
            .x_axis
            .length()
            .max(a.y_axis.length())
            .max(a.z_axis.length());
        let got = largest_scale(row_major(a));
        assert!((got / want - 1.0).abs() < 1e-5, "{a}: {got} against {want}");
    }
}

#[test]
fn sphere_scale_keeps_a_sphere_inside_the_image_of_its_ball() {
    let mut rng = Rng::new(0x5ce1);
    let shear =
        |x: f32, y: f32| Mat3::from_cols(Vec3::X, Vec3::new(x, 1.0, 0.0), Vec3::new(0.0, y, 1.0));
    let mut cases = vec![
        shear(4.0, -3.0),
        shear(1.0, 1.0) * 1e-25,
        shear(1.0, 1.0) * 1e20,
    ];
    for _ in 0..1000 {
        let a = random_affine(&mut rng).matrix3;
        cases.push(a * shear(rng.range(-3.0, 3.0), rng.range(-3.0, 3.0)));
    }
    for m in cases {
        // The smallest singular value: the image of the unit ball holds the ball of that radius.
        let smallest = 1.0 / largest_singular_value(m.as_dmat3().inverse());
        let got = f64::from(sphere_scale(row_major(m)));
        assert!(
            got > 0.0 && got <= smallest * (1.0 + 1e-5),
            "{m}: {got} against {smallest}"
        );
    }
    assert_eq!(sphere_scale([0.0; 9]), 0.0);
    // A rotation and a scale along the axes, mirrored or not, scales the radius by the least
    // scale.
    for _ in 0..1000 {
        let s = rng.range(0.01, 100.0);
        let stretch = [rng.range(1.0, 10.0), rng.range(1.0, 10.0)];
        let mirror = if rng.f32() < 0.5 { -1.0 } else { 1.0 };
        let q = Quat::from_array([
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        ])
        .normalize();
        let m = Mat3::from_quat(q)
            * Mat3::from_diagonal(Vec3::new(s * stretch[0], s * stretch[1], mirror * s));
        let got = sphere_scale(row_major(m));
        assert!((got / s - 1.0).abs() < 1e-5, "{m}: {got} against {s}");
    }
}

#[test]
fn linear_inverse_holds_at_any_uniform_size() {
    let m = Mat3::from_cols(
        Vec3::new(1.0, 0.25, 0.0),
        Vec3::new(0.5, 1.0, 0.25),
        Vec3::new(0.0, -0.5, 2.0),
    );
    for size in [1e-30, 1e-20, 1e-13, 1.0, 1e13, 1e20, 1.5e38] {
        let s = m * size;
        let inverse = Mat3::from_cols_array(&linear_inverse(row_major(s))).transpose();
        let one = inverse * s;
        assert!(one.abs_diff_eq(Mat3::IDENTITY, 1e-5), "{size}: {one}");
    }
}

/// The curve fills an aligned cube before it leaves it, so the cells of one have consecutive
/// indices.
#[test]
fn the_hilbert_curve_steps_from_each_cell_to_one_that_shares_a_face() {
    const SIDE: u32 = 16;
    for corner in [[0; 3], [0xFFFF0, 0x5A5A0, 0x00400]] {
        let mut cells: Vec<(u64, [u32; 3])> = (0..SIDE.pow(3))
            .map(|i| {
                let c = [i % SIDE, i / SIDE % SIDE, i / (SIDE * SIDE)];
                let cell = std::array::from_fn(|a| corner[a] + c[a]);
                (hilbert_index(cell), cell)
            })
            .collect();
        cells.sort_unstable();
        for w in cells.windows(2) {
            let ((i, a), (j, b)) = (w[0], w[1]);
            let steps: u32 = a.iter().zip(b).map(|(a, b)| a.abs_diff(b)).sum();
            assert_eq!((j - i, steps), (1, 1), "{a:x?} to {b:x?}");
        }
    }
}

/// A body that turns about a moving pivot, by poses in f64: where it takes a point.
struct Body {
    axis: DVec3,
    angle: f64,
    pivot: DVec3,
    drift: DVec3,
    scale: DVec3,
}

impl Body {
    fn random(rng: &mut Rng, angle: f64) -> Self {
        let mut v = |r: f32| DVec3::from_array([0; 3].map(|_| f64::from(rng.range(-r, r))));
        Self {
            axis: v(1.0).normalize(),
            angle,
            pivot: v(2.0),
            drift: v(1.0),
            scale: DVec3::splat(1.5) + v(1.0),
        }
    }

    fn linear(&self, t: f64) -> DMat3 {
        DMat3::from_axis_angle(self.axis, self.angle * t) * DMat3::from_diagonal(self.scale)
    }

    fn at(&self, p: DVec3, t: f64) -> DVec3 {
        self.pivot + self.drift * t + self.linear(t) * p
    }
}

/// A point of a rolling body follows the arc its poses lie on, whether they are evenly spaced or not,
/// from a crawl to nearly half a turn a frame.
#[test]
fn three_poses_give_the_path_of_a_turning_body() {
    let mut rng = Rng::new(11);
    for _ in 0..20_000 {
        let angle = f64::from(rng.range(0.05, 3.1));
        let b = Body::random(&mut rng, angle);
        let p = DVec3::from_array([0; 3].map(|_| f64::from(rng.range(-1.0, 1.0))));
        let ratio = rng.range(0.8, 1.25);
        let linear = [0.0, -1.0].map(|t| row_major(b.linear(t).as_mat3()));
        let x = [0.0, -1.0, -1.0 - f64::from(ratio)].map(|t| b.at(p, t).as_vec3().to_array());
        // The poses round by some 1e-6 at these coordinates and the second difference of three divides
        // that by the square of the angle; the path gets back the square of its own.
        for time in [-0.5f32, -0.2, 0.2, 0.5] {
            let got = Vec3::from_array(turn_offset(linear, x, true, ratio, time));
            let want = (b.at(p, f64::from(time)) - b.at(p, 0.0)).as_vec3();
            // Halves hold the arm and the drift.
            assert!(
                got.distance(want) < 5e-3,
                "{angle} {time}: {got} against {want}"
            );
        }
    }
}

/// Two poses do for a body whose axis only slides along itself.
#[test]
fn two_poses_give_the_path_about_a_fixed_axis() {
    let mut rng = Rng::new(12);
    for _ in 0..20_000 {
        let angle = f64::from(rng.range(0.05, 3.1));
        let mut b = Body::random(&mut rng, angle);
        b.drift = b.axis * f64::from(rng.range(-1.0, 1.0));
        let p = DVec3::from_array([0; 3].map(|_| f64::from(rng.range(-1.0, 1.0))));
        let linear = [0.0, -1.0].map(|t| row_major(b.linear(t).as_mat3()));
        let x = [0.0, -1.0, 0.0].map(|t| b.at(p, t).as_vec3().to_array());
        for time in [-0.5f32, 0.25] {
            let got = Vec3::from_array(turn_offset(linear, x, false, 1.0, time));
            let want = (b.at(p, f64::from(time)) - b.at(p, 0.0)).as_vec3();
            assert!(
                got.distance(want) < 5e-3,
                "{angle} {time}: {got} against {want}"
            );
        }
    }
}

/// What a body shows at a place later comes from the point that gets there, past whole turns too.
#[test]
fn a_turning_bodys_source_ends_up_where_it_is_looked_for() {
    let mut rng = Rng::new(13);
    for _ in 0..20_000 {
        let angle = f64::from(rng.range(0.0, 20.0));
        let b = Body::random(&mut rng, angle);
        let p = DVec3::from_array([0; 3].map(|_| f64::from(rng.range(-1.0, 1.0))));
        let other = DVec3::from_array([0; 3].map(|_| f64::from(rng.range(-1.0, 1.0))));
        let time = rng.range(-0.5, 0.5);
        let v = |v: DVec3| v.as_vec3().to_array();
        let got = Vec3::from_array(turn_source(
            v(b.at(other, 0.0)),
            v(b.pivot),
            v(b.drift),
            v(b.axis * b.angle),
            v(b.at(p, f64::from(time))),
            time,
        ));
        let want = b.at(p, 0.0).as_vec3();
        assert!(
            got.distance(want) < 5e-5,
            "{angle} {time}: {got} against {want}"
        );
    }
}
