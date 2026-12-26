//! Gaussian splats against a CPU render that sorts and blends every splat along each ray.

use std::f64::consts::PI;

use orr_gpu::KernelSet;
use orr_lighting::ViewLighting;
use orr_math::{Affine3, DAffine3, DMat3, DQuat, DVec2, DVec3, Mat3, Quat, Vec2, Vec3};
use orr_pack::splats::{Splat, Splats};
use orr_scene::{DirectionalLight, DiscProfile, Light};
use tests::lighting::assert_clean;
use tests::lighting::bed::{
    Accumulated, Bed, EXTENT, Item, MIRROR, Paths, Spec, WHITE_FLOOR, WHITE_FLOOR_ALBEDO, look,
    pixel_of, pixel_ray, rec2020, reference, render_paths,
};

const WHITE_NITS: f64 = 40.0;
/// Coefficients per splat: degrees 1 to 3.
const HARMONICS: usize = 15;
const FRAMES: u32 = 256;
/// The opacity below which a splat ends.
const CUTOFF: f64 = 0.0113;

/// A field about 0.5 m around the origin: round, long and flat splats, faint to solid.
fn field() -> (Vec<Splat>, Vec<[f32; 3]>) {
    // The fractional parts of multiples of an irrational number fill [-1, 1) evenly.
    let mut k = 0u32;
    let mut draw = move || {
        k += 1;
        (f64::from(k) * 0.754_877_666_246_693).fract() as f32 * 2.0 - 1.0
    };
    let mut triple = || [draw(), draw(), draw()];
    let splats = (0..24)
        .map(|_| {
            let [x, y, z] = triple();
            let [a, b, c] = triple();
            Splat {
                position: triple().map(|v| 0.4 * v),
                // Not of unit length, as captures store them.
                rotation: [x, y, z, a + 0.1],
                scale: triple().map(|v| 0.09 * (1.4 * v).exp()),
                opacity: 0.5 + 0.49 * b,
                color: [0.5 + 0.4 * c, 0.5 + 0.4 * b, 0.5 - 0.4 * c],
            }
        })
        .collect::<Vec<_>>();
    let harmonics = (0..HARMONICS * splats.len())
        .map(|_| triple().map(|v| 0.12 * v))
        .collect();
    (splats, harmonics)
}

/// The field as the CPU renders it.
struct Field {
    splats: Vec<Splat>,
    harmonics: Vec<[f32; 3]>,
    place: DAffine3,
    /// Whether colors are linear, not sRGB.
    linear: bool,
}

impl Field {
    /// Center and covariance of splat `i` in the world.
    fn world(&self, i: usize) -> (DVec3, DMat3) {
        let s = &self.splats[i];
        let turn = DMat3::from_quat(DQuat::from_array(s.rotation.map(f64::from)).normalize());
        let axes = self.place.matrix3
            * turn
            * DMat3::from_diagonal(DVec3::from_array(s.scale.map(f64::from)));
        let center = self
            .place
            .transform_point3(DVec3::from_array(s.position.map(f64::from)));
        (center, axes * axes.transpose())
    }

    /// The color of splat `i` toward `eye` as the field holds it, by the reference implementation's
    /// `eval_sh`.
    fn color(&self, i: usize, eye: DVec3) -> DVec3 {
        let s = &self.splats[i];
        // The field's harmonics turn with it.
        let columns = self.place.matrix3.to_cols_array_2d();
        let turn = DMat3::from_cols_array_2d(&columns.map(|c| DVec3::from(c).normalize().into()));
        let d = turn.transpose() * (self.world(i).0 - eye).normalize();
        let (x, y, z) = (d.x, d.y, d.z);
        let (xx, yy, zz) = (x * x, y * y, z * z);
        let basis = [
            -0.4886025119029199 * y,
            0.4886025119029199 * z,
            -0.4886025119029199 * x,
            1.0925484305920792 * x * y,
            -1.0925484305920792 * y * z,
            0.31539156525252005 * (2.0 * zz - xx - yy),
            -1.0925484305920792 * x * z,
            0.5462742152960396 * (xx - yy),
            -0.5900435899266435 * y * (3.0 * xx - yy),
            2.890611442640554 * x * y * z,
            -0.4570457994644658 * y * (4.0 * zz - xx - yy),
            0.3731763325901154 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
            -0.4570457994644658 * x * (4.0 * zz - xx - yy),
            1.445305721320277 * z * (xx - yy),
            -0.5900435899266435 * x * (xx - 3.0 * yy),
        ];
        let own = &self.harmonics[HARMONICS * i..][..HARMONICS];
        DVec3::from_array(std::array::from_fn(|c| {
            let sum: f64 = basis
                .iter()
                .zip(own)
                .map(|(b, h)| b * f64::from(h[c]))
                .sum();
            (f64::from(s.color[c]) + sum).max(0.0)
        }))
    }

    /// The light of `color`, as the field holds colors.
    fn light(&self, color: DVec3) -> DVec3 {
        let linear = color.to_array().map(|c| {
            if self.linear {
                c as f32
            } else {
                orr_color::srgb_decode(c) as f32
            }
        });
        WHITE_NITS * DVec3::from_array(rec2020(linear).map(f64::from))
    }

    /// The splats along the ray from `o` along `d` as the camera of `spec` sees them, flat, each
    /// by how far along the view's axis its center lies and its opacity.
    fn seen(&self, spec: &Spec, d: DVec3) -> Vec<(f64, usize, f64)> {
        let view = look(spec.eye, spec.target).as_dquat().inverse();
        let half = (0.5 * f64::from(spec.fov_y)).tan();
        let ray = view * d;
        let at = DVec2::new(ray.x, ray.y) / -ray.z;
        (0..self.splats.len())
            .filter_map(|i| {
                let (center, covariance) = self.world(i);
                let c = view * (center - spec.eye.as_dvec3());
                let depth = -c.z;
                let aspect = f64::from(EXTENT[0]) / f64::from(EXTENT[1]);
                if depth <= 0.0
                    || c.x.abs() > 1.2 * half * aspect * depth
                    || c.y.abs() > 1.2 * half * depth
                {
                    return None;
                }
                let v = DMat3::from_quat(view);
                let covariance = v * covariance * v.transpose();
                // The rows of the projection's derivative at the center.
                let jx = DVec3::new(1.0, 0.0, c.x / depth) / depth;
                let jy = DVec3::new(0.0, 1.0, c.y / depth) / depth;
                let (a, b, e) = (
                    jx.dot(covariance * jx),
                    jx.dot(covariance * jy),
                    jy.dot(covariance * jy),
                );
                let p = at - DVec2::new(c.x, c.y) / depth;
                let q = (e * p.x * p.x - 2.0 * b * p.x * p.y + a * p.y * p.y) / (a * e - b * b);
                let alpha = f64::from(self.splats[i].opacity) * (-0.5 * q).exp();
                (alpha >= CUTOFF).then_some((depth, i, alpha))
            })
            .collect()
    }

    /// The splats along the ray from `o` along unit `d`, each where it is densest.
    fn met(&self, o: DVec3, d: DVec3) -> Vec<(f64, usize, f64)> {
        (0..self.splats.len())
            .filter_map(|i| {
                let (center, covariance) = self.world(i);
                let m = covariance.inverse();
                let to = o - center;
                let t = -to.dot(m * d) / d.dot(m * d);
                let p = to + t * d;
                let alpha = f64::from(self.splats[i].opacity) * (-0.5 * p.dot(m * p)).exp();
                (t > 0.0 && alpha >= CUTOFF).then_some((t, i, alpha))
            })
            .collect()
    }

    /// `splats` blended front to back as `eye` sees them, in the field's own colors: the light of
    /// the blend over what it covers, how much goes through, and between them the mean square of a
    /// ray's light that takes the color of the one splat it stops at, which takes more noise than
    /// one that draws several.
    fn blend(&self, mut splats: Vec<(f64, usize, f64)>, eye: DVec3) -> (DVec3, DVec3, f64) {
        splats.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mut sum, mut square, mut open) = (DVec3::ZERO, DVec3::ZERO, 1.0);
        for (_, i, alpha) in splats {
            let color = self.color(i, eye);
            let light = self.light(color);
            sum += open * alpha * color;
            square += open * alpha * light * light;
            open *= 1.0 - alpha;
        }
        if open == 1.0 {
            return (DVec3::ZERO, DVec3::ZERO, 1.0);
        }
        let covered = 1.0 - open;
        (covered * self.light(sum / covered), square, open)
    }
}

/// Asserts that `got`, the mean of `samples` draws, is `mean` but for noise of a draw's `variance`
/// and the G-buffer's rounding of light.
fn assert_mean(what: &str, got: [f64; 3], mean: DVec3, variance: DVec3, samples: f64) {
    for c in 0..3 {
        let room =
            5.0 * (variance[c].max(0.0) / samples).sqrt() + 0.003 * mean[c] + 1e-4 * WHITE_NITS;
        assert!(
            (got[c] - mean[c]).abs() <= room,
            "{what}: channel {c} is {}, {} expected within {room}",
            got[c],
            mean[c]
        );
    }
}

/// A field shows to the camera as its splats flattened, sorted and blended, and in a mirror and to a
/// floor as their 3D shapes are, with each splat's color toward whatever sees it. It lights the
/// floor, and shades it from the sun by what gets through.
#[test]
fn a_field_shows_and_lights_as_its_splats_sorted_and_blended() {
    let (splats, harmonics) = field();
    // Stretched, so that directions, normals and the harmonics don't transform alike.
    let place = Affine3::from_scale_rotation_translation(
        Vec3::new(1.2, 0.8, 1.0),
        Quat::from_rotation_y(0.7),
        Vec3::new(-0.4, 1.1, 0.0),
    );
    let sun = Vec3::new(0.35, 1.0, -0.3).normalize();
    const SUN_LUX: f64 = 60.0;
    let turn = Mat3::from_rotation_y(-0.649);
    let mirror = Vec3::new(1.2, 0.9, -0.9);
    let spec = Spec {
        copies: vec![
            Item {
                model: WHITE_FLOOR,
                linear: Mat3::IDENTITY,
                at: Vec3::ZERO,
            },
            Item {
                model: MIRROR,
                linear: 0.6 * turn,
                at: mirror,
            },
        ],
        lights: vec![Light::Directional(DirectionalLight {
            direction_to_light: sun,
            illuminance: Vec3::splat(SUN_LUX as f32),
            angular_radius: 1e-3,
            disc: DiscProfile::Uniform,
        })],
        environment: None,
        eye: Vec3::new(0.0, 1.2, 4.0),
        target: Vec3::new(0.0, 0.8, 0.0),
        fov_y: 0.7,
        focus: None,
    };
    let mut bed = Bed::with(spec.clone());
    let mut packed = Splats::new(3, false);
    for (splat, own) in splats.iter().zip(harmonics.chunks(HARMONICS)) {
        packed.push(splat, own);
    }
    bed.set_splats(&packed, place, WHITE_NITS as f32);
    let mut field = Field {
        splats,
        harmonics,
        place: place.as_daffine3(),
        linear: false,
    };
    let kernels = KernelSet::default();
    let image = render_paths(&mut bed, &Paths::new(&kernels, reference(0)), FRAMES, 1);
    shows("reference", &spec, &field, &image, mirror, turn * Vec3::Z);
    lights(&spec, &field, &image, sun.as_dvec3(), SUN_LUX);
    // Real time takes what the camera sees from the G-buffer.
    let image = render_paths(
        &mut bed,
        &Paths::new(&kernels, ViewLighting::default()),
        FRAMES,
        1,
    );
    shows("real time", &spec, &field, &image, mirror, turn * Vec3::Z);
    // The same colors as linear ones.
    let mut packed = Splats::new(3, true);
    for (splat, own) in field.splats.iter().zip(field.harmonics.chunks(HARMONICS)) {
        packed.push(splat, own);
    }
    bed.set_splats(&packed, place, WHITE_NITS as f32);
    field.linear = true;
    let image = render_paths(&mut bed, &Paths::new(&kernels, reference(0)), FRAMES, 1);
    shows(
        "linear colors",
        &spec,
        &field,
        &image,
        mirror,
        turn * Vec3::Z,
    );
    assert_clean();
}

/// Every block of pixels that sees nothing behind the field, straight or in the mirror.
fn shows(what: &str, spec: &Spec, field: &Field, image: &Accumulated, mirror: Vec3, facing: Vec3) {
    const BLOCK: u32 = 8;
    let eye = spec.eye.as_dvec3();
    let (facing, mirror) = (facing.as_dvec3(), mirror.as_dvec3());
    let mut blocks = [0; 2];
    for block in 0..(EXTENT[0] / BLOCK) * (EXTENT[1] / BLOCK) {
        let corner = [block % (EXTENT[0] / BLOCK), block / (EXTENT[0] / BLOCK)].map(|k| k * BLOCK);
        let mut sums = (DVec3::ZERO, DVec3::ZERO, 0.0);
        let mut mirrored = 0;
        for k in 0..BLOCK * BLOCK {
            let [x, y] = [corner[0] + k % BLOCK, corner[1] + k / BLOCK];
            let d = pixel_ray(spec, Vec2::new(x as f32, y as f32) + 0.5);
            let t = facing.dot(mirror - eye) / facing.dot(d);
            let at = eye + t * d - mirror;
            let right = DVec3::Y.cross(facing);
            let on = at.dot(right).abs() < 0.6 && at.y.abs() < 0.6;
            let edge = (at.dot(right).abs().max(at.y.abs()) - 0.6).abs() < 0.05;
            let floor = -eye.y / d.y;
            let floored = floor > 0.0 && (eye + floor * d).z > -5.2;
            if edge || (floored && !on) {
                sums.2 = -1.0;
                break;
            }
            let straight = field.blend(field.seen(spec, d), eye);
            let mut pixel = straight;
            if on {
                mirrored += 1;
                let from = eye + t * d;
                let past = field.blend(field.met(from, d - 2.0 * d.dot(facing) * facing), from);
                pixel.0 += straight.2 * past.0;
                pixel.1 += straight.2 * past.1;
            }
            sums.0 += pixel.0;
            sums.1 += pixel.1 - pixel.0 * pixel.0;
            sums.2 += pixel.0.element_sum();
        }
        // Blocks of the mirror's edge and the floor count for nothing, nor do black ones.
        if sums.2 <= 0.0 || (mirrored > 0 && mirrored < BLOCK * BLOCK) {
            continue;
        }
        let n = f64::from(BLOCK * BLOCK);
        let middle = Vec2::from(corner.map(|c| (c + BLOCK / 2) as f32));
        assert_mean(
            &format!("{what}, the block at {corner:?}, {mirrored} pixels mirrored"),
            image.around(middle, BLOCK / 2),
            sums.0 / n,
            sums.1 / n,
            n * f64::from(FRAMES),
        );
        blocks[usize::from(mirrored > 0)] += 1;
    }
    assert!(blocks[0] >= 12 && blocks[1] >= 4, "{blocks:?} blocks seen");
}

/// Patches of the floor in the field's shade and out of it.
fn lights(spec: &Spec, field: &Field, image: &Accumulated, sun: DVec3, lux: f64) {
    const HALF: u32 = 2;
    // Rays from each pixel's point by the cosine, as the floor scatters them.
    const SIDE: u32 = 24;
    let eye = spec.eye.as_dvec3();
    let albedo = f64::from(WHITE_FLOOR_ALBEDO);
    let direct = DVec3::splat(albedo / PI * lux * sun.y);
    let shade = field.place.translation - sun * (field.place.translation.y / sun.y);
    for off in [
        DVec3::ZERO,
        DVec3::new(0.15, 0.0, 0.2),
        DVec3::new(-0.25, 0.0, 0.1),
        DVec3::new(1.0, 0.0, 0.2),
    ] {
        let at = pixel_of(spec, (shade + off).as_vec3());
        let corner = [at.x, at.y].map(|c| c.round() as u32 - HALF);
        let pixels = f64::from(4 * HALF * HALF);
        let (mut mean, mut variance, mut sunlit) = (DVec3::ZERO, DVec3::ZERO, 0.0);
        for k in 0..4 * HALF * HALF {
            let [x, y] = [corner[0] + k % (2 * HALF), corner[1] + k / (2 * HALF)];
            let d = pixel_ray(spec, Vec2::new(x as f32, y as f32) + 0.5);
            let p = eye - d * (eye.y / d.y);
            assert!(field.seen(spec, d).is_empty(), "splats in front of {p}");
            let (mut bounce, mut square) = (DVec3::ZERO, DVec3::ZERO);
            for k in 0..SIDE * SIDE {
                let u = [k % SIDE, k / SIDE].map(|v| (f64::from(v) + 0.5) / f64::from(SIDE));
                let (r, phi) = (u[0].sqrt(), 2.0 * PI * u[1]);
                let d = DVec3::new(r * phi.cos(), (1.0 - u[0]).sqrt(), r * phi.sin());
                let b = field.blend(field.met(p, d), p);
                bounce += albedo * b.0 / f64::from(SIDE * SIDE);
                square += albedo * albedo * b.1 / f64::from(SIDE * SIDE);
            }
            let open = field.blend(field.met(p, sun), p).2;
            mean += (bounce + open * direct) / pixels;
            variance += (square - bounce * bounce + direct * direct * open * (1.0 - open)) / pixels;
            sunlit += open / pixels;
        }
        assert_mean(
            &format!("the floor at {}, {sunlit} of the sun through", shade + off),
            image.around(at, HALF),
            mean,
            variance,
            pixels * f64::from(FRAMES),
        );
    }
}
