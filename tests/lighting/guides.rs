//! Ray reconstruction guides on the bed's scenes: albedo, normal and roughness against the
//! materials, emission and sky defaults, mirror chains and the glass they meet, specular motion
//! under camera motion, and the sources of the history reset.

use orr_gpu::KernelSet;
use orr_lighting::{GuideKind, LightingDebugView, ViewLighting};
use orr_math::{Mat2, Mat3, Quat, Vec2, Vec3};
use orr_pack::material::{Material, slot};
use orr_scene::{BoundTexture, GlowRange, Light, MaterialGpu, ViewDesc};
use tests::lighting::assert_clean;
use tests::lighting::bed::{
    Analytic, Bed, EMITTER, EXTENT, FLOOR, GLASS_SLAB, GuideImages, Item, MIRROR, MIRROR_SPHERE,
    Paths, SKY, SLAB_THICKNESS, SUN, Spec, StrandRow, TINTED_SLAB, look,
};

fn paths(settings: ViewLighting) -> Paths {
    Paths::new(&KernelSet::default(), settings)
}

/// One frame of `bed` through the view dispatch and the guide resolve; its guides.
fn guides(bed: &mut Bed) -> GuideImages {
    let p = paths(ViewLighting::default());
    bed.accumulate(1, 0, &mut |list, f| p.record(list, f));
    bed.guides()
}

fn rgb(p: [f32; 4]) -> Vec3 {
    Vec3::new(p[0], p[1], p[2])
}

/// A material color of the bed, stated in linear Rec.709, as the G-buffer holds it.
fn rec2020(c: [f32; 3]) -> Vec3 {
    Vec3::from(tests::lighting::bed::rec2020(c))
}

/// Within half a step of the RGBA16F guides below 1, and `slack`, of `want` in every channel.
fn near(got: Vec3, want: Vec3, slack: f32) -> bool {
    (got - want).abs().max_element() <= 2f32.powi(-12) + slack
}

const UP_NORMAL: f32 = 1e-3;
const FLOOR_ROUGHNESS: f32 = 0.8;

#[test]
fn guides_hold_the_material_albedo_and_sky_defaults() {
    let mut bed = Bed::new(Analytic::SunAndGround);
    let g = guides(&mut bed);
    let (mut sky, mut floor, mut sphere) = (0, 0, 0);
    for i in 0..g.depth.len() {
        let (diffuse, specular) = (rgb(g.diffuse_albedo[i]), rgb(g.specular_albedo[i]));
        let n = g.normal_roughness[i];
        assert_eq!(g.specular_motion[i], g.motion[i], "pixel {i}");
        // The previous position comes back through the copy's transform, so the two uvs round
        // apart in f32.
        assert!(
            g.motion[i].iter().all(|m| m.abs() < 2f32.powi(-22)),
            "a cut frame has no motion, pixel {i}: {:?}",
            g.motion[i]
        );
        if g.depth[i][0] == 0.0 {
            sky += 1;
            assert!(near(diffuse, Vec3::splat(0.5), 0.0), "sky {i}: {diffuse}");
            assert_eq!(specular, Vec3::ZERO, "sky {i}");
            assert_eq!(n, [0.0; 4], "sky {i}");
            continue;
        }
        let normal = rgb(n);
        assert!((normal.length() - 1.0).abs() < 2e-3, "pixel {i}: {normal}");
        if (normal - Vec3::Y).length() < UP_NORMAL {
            floor += 1;
            // The resolve widens roughness where neighbors' normals differ.
            assert!(n[3] >= FLOOR_ROUGHNESS - 1e-3, "floor {i}: {n:?}");
            assert!(specular.min_element() > 0.0, "floor {i}");
        } else {
            sphere += 1;
            // Diffuse albedo 1, no specular.
            assert!(near(diffuse, Vec3::ONE, 0.02), "sphere {i}: {diffuse}");
            assert_eq!(specular, Vec3::ZERO, "sphere {i}");
        }
    }
    assert!(
        sky > 100 && floor > 100 && sphere > 100,
        "{sky} {floor} {sphere}"
    );

    // The debug view shows the guide the target holds.
    let p = paths(ViewLighting {
        debug_view: LightingDebugView::Guide(GuideKind::DiffuseAlbedo),
        ..ViewLighting::default()
    });
    let shown = bed.accumulate(1, 0, &mut |list, f| p.record(list, f));
    for (i, s) in shown.mean.iter().enumerate() {
        let target = rgb(g.diffuse_albedo[i]);
        assert!(near(rgb(*s), target, 1e-3), "pixel {i}: {s:?} {target}");
        assert_eq!(s[3], if g.depth[i][0] > 0.0 { 1.0 } else { 0.0 });
    }
    assert_clean();
}

#[test]
fn cornell_box_walls_take_their_base_colors_and_the_emitter_its_emission() {
    let mut bed = Bed::new(Analytic::CornellBox);
    let g = guides(&mut bed);
    let colors = [
        rec2020([0.73; 3]),
        rec2020([0.63, 0.065, 0.05]),
        rec2020([0.14, 0.45, 0.091]),
        // The emitter, whose pre-exposed emission fills the diffuse albedo guide.
        Vec3::ONE,
    ];
    let mut counts = [0; 4];
    for (i, d) in g.diffuse_albedo.iter().enumerate() {
        if g.depth[i][0] == 0.0 {
            continue;
        }
        let d = rgb(*d);
        let k = colors
            .iter()
            .position(|&c| near(d, c, 0.02))
            .unwrap_or_else(|| panic!("pixel {i}: diffuse albedo {d} is no wall's"));
        counts[k] += 1;
    }
    assert!(
        counts[..3].iter().all(|&n| n > 100) && counts[3] > 0,
        "{counts:?}"
    );
    assert_clean();
}

/// A denoiser that takes a range for surfaces that glow gets a colored lamp far brighter than white
/// with its hue in both the guide and the radiance, and every albedo over the range's divisor.
#[test]
fn a_glow_range_keeps_the_hue_of_a_lamp_brighter_than_white() {
    const EMISSION: Vec3 = Vec3::new(40.0, 10.0, 2.5);
    let glow = GlowRange {
        albedo: 16.0,
        divisor: 4.0,
        radiance: 32.0,
    };
    let mut bed = Bed::new(Analytic::CornellBox);
    let lamp = Material {
        base_color: [0.0; 3],
        specular_weight: 0.0,
        emission_color: (EMISSION / EMISSION.x).to_array(),
        emission_luminance: EMISSION.x,
        ..Material::default()
    };
    let lamp = MaterialGpu::new(&lamp, &[BoundTexture::NONE; slot::COUNT]);
    let id = bed.material(EMITTER);
    bed.write_materials(|w| w.update(id, &lamp).unwrap());
    let [(g, light), (ranged_g, ranged_light)] = [None, Some(glow)].map(|glow| {
        let mut p = paths(ViewLighting::default());
        p.glow = glow;
        let light = bed.accumulate(1, 0, &mut |list, f| p.record(list, f));
        (bed.guides(), light.mean)
    });
    // Half floats round by at most this share of a value.
    let is = |got: [f32; 4], want: Vec3| {
        (rgb(got) - want).abs().max_element() <= 2f32.powi(-10) * want.max_element()
    };
    let (mut lamps, mut walls) = (0, 0);
    for i in 0..g.depth.len() {
        if g.depth[i][0] == 0.0 {
            continue;
        }
        let (diffuse, ranged) = (g.diffuse_albedo[i], ranged_g.diffuse_albedo[i]);
        if rgb(diffuse) == Vec3::ONE {
            lamps += 1;
            assert!(is(light[i], EMISSION), "lamp {i}: {:?}", light[i]);
            let guide = EMISSION * (glow.albedo / EMISSION.x / glow.divisor);
            assert!(is(ranged, guide), "lamp {i}: {ranged:?}");
            let kept = EMISSION * (glow.radiance / EMISSION.x);
            assert!(is(ranged_light[i], kept), "lamp {i}: {:?}", ranged_light[i]);
        } else {
            walls += 1;
            let want = rgb(diffuse) / glow.divisor;
            assert!(is(ranged, want), "wall {i}: {ranged:?} {want}");
        }
        let (specular, ranged) = (rgb(g.specular_albedo[i]), ranged_g.specular_albedo[i]);
        assert!(is(ranged, specular / glow.divisor), "pixel {i}: {ranged:?}");
    }
    assert!(lamps > 0 && walls > 100, "{lamps} {walls}");
    assert_clean();
}

#[test]
fn subsurface_pixels_take_the_subsurface_color_share() {
    let mut bed = Bed::new(Analytic::SubsurfaceSlab);
    let g = guides(&mut bed);
    // The skin slab: subsurface weight 1 in this color; no diffuse lobe of its own.
    let color = rec2020([0.9, 0.6, 0.5]);
    let mut top = 0;
    for i in 0..g.depth.len() {
        let n = g.normal_roughness[i];
        let flat = (rgb(n) - Vec3::Y).length() < UP_NORMAL;
        // The skin's roughness is 0.3; the floor's 0.8 or more.
        if g.depth[i][0] == 0.0 || !flat || n[3] > 0.6 {
            continue;
        }
        top += 1;
        // What the specular layer does not reflect enters the subsurface lobe.
        let share = rgb(g.diffuse_albedo[i]) / color + rgb(g.specular_albedo[i]);
        assert!(near(share, Vec3::ONE, 0.04), "pixel {i}: {share}");
    }
    assert!(top > 100, "{top}");
    assert_clean();
}

/// A floor and a mirror tilted slightly down about x, under the sun and sky.
fn mirror_scene() -> (Spec, Mirror) {
    let mirror = Mirror {
        center: Vec3::new(0.0, 1.1, -1.0),
        linear: Mat3::from_rotation_x(0.05),
    };
    let spec = Spec {
        copies: vec![
            Item {
                model: FLOOR,
                linear: Mat3::IDENTITY,
                at: Vec3::ZERO,
            },
            Item {
                model: MIRROR,
                linear: mirror.linear,
                at: mirror.center,
            },
        ],
        lights: vec![Light::Directional(SUN)],
        environment: Some(SKY),
        eye: Vec3::new(0.0, 1.3, 2.5),
        target: Vec3::new(0.0, 1.0, -1.0),
        fov_y: 0.8,
        focus: None,
    };
    (spec, mirror)
}

/// The bed's mirror model placed: a 2 m square facing local +z.
struct Mirror {
    center: Vec3,
    linear: Mat3,
}

/// The floor model: a 10 m square at y = 0.
const FLOOR_HALF: f32 = 5.0;

/// What a camera ray reaches, analytically.
enum Ray {
    Floor,
    /// The mirror at `x1`, its reflection reaching the floor `t` beyond.
    MirrorToFloor {
        x1: Vec3,
        t: f32,
    },
    MirrorToSky,
    /// Too near an edge to tell from one sample.
    Edge,
    Sky,
}

impl Mirror {
    fn normal(&self) -> Vec3 {
        self.linear * Vec3::Z
    }

    /// Distance along `dir` from `o` to the mirror, if it lands inside its square shrunk by
    /// `margin`, and whether it lands within the square at all.
    fn hit(&self, o: Vec3, dir: Vec3, margin: f32) -> Option<(f32, bool)> {
        let n = self.normal();
        let t = (self.center - o).dot(n) / dir.dot(n);
        if t.is_nan() || t <= 0.0 {
            return None;
        }
        let local = self.linear.transpose() * (o + dir * t - self.center);
        let reach = local.x.abs().max(local.y.abs());
        (reach <= 1.0 + margin).then_some((t, reach <= 1.0 - margin))
    }
}

fn floor_hit(o: Vec3, dir: Vec3) -> Option<(f32, f32)> {
    let t = -o.y / dir.y;
    let p = o + dir * t;
    (t > 0.0).then_some((t, p.x.abs().max(p.z.abs())))
}

const MARGIN: f32 = 0.05;

fn trace(m: &Mirror, o: Vec3, dir: Vec3) -> Ray {
    let floor = floor_hit(o, dir);
    match m.hit(o, dir, MARGIN) {
        Some((t, inside)) if floor.is_none_or(|(tf, _)| t < tf) => {
            if !inside {
                return Ray::Edge;
            }
            let x1 = o + dir * t;
            let n = m.normal();
            let reflected = dir - 2.0 * dir.dot(n) * n;
            match floor_hit(x1, reflected) {
                Some((t, reach)) if reach < FLOOR_HALF - MARGIN => Ray::MirrorToFloor { x1, t },
                Some((_, reach)) if reach < FLOOR_HALF + MARGIN => Ray::Edge,
                _ => Ray::MirrorToSky,
            }
        }
        Some(_) => Ray::Edge,
        None => match floor {
            Some((_, reach)) if reach < FLOOR_HALF - MARGIN => Ray::Floor,
            Some((_, reach)) if reach < FLOOR_HALF + MARGIN => Ray::Edge,
            _ => Ray::Sky,
        },
    }
}

/// A bed camera: its eye, world-from-view rotation and projection.
struct Camera {
    eye: Vec3,
    rotation: Quat,
    f: f32,
    aspect: f32,
}

impl Camera {
    fn new(spec: &Spec) -> Self {
        Self {
            eye: spec.eye,
            rotation: look(spec.eye, spec.target),
            f: 1.0 / (0.5 * spec.fov_y).tan(),
            aspect: EXTENT[0] as f32 / EXTENT[1] as f32,
        }
    }

    /// The unit world direction through the center of pixel `i`, and its ndc.
    fn pixel(&self, i: usize) -> (Vec3, Vec2) {
        let (x, y) = (i as u32 % EXTENT[0], i as u32 / EXTENT[0]);
        let ndc = Vec2::new(
            (x as f32 + 0.5) / EXTENT[0] as f32 * 2.0 - 1.0,
            (y as f32 + 0.5) / EXTENT[1] as f32 * 2.0 - 1.0,
        );
        let view = Vec3::new(ndc.x * self.aspect / self.f, -ndc.y / self.f, -1.0);
        ((self.rotation * view).normalize(), ndc)
    }

    /// The unit world direction through `ndc`.
    fn dir(&self, ndc: Vec2) -> Vec3 {
        let view = Vec3::new(ndc.x * self.aspect / self.f, -ndc.y / self.f, -1.0);
        (self.rotation * view).normalize()
    }

    /// The ndc of world point `p`, or of direction `p` at infinity with `point` false.
    fn ndc(&self, p: Vec3, point: bool) -> Vec2 {
        let v = self.rotation.inverse() * if point { p - self.eye } else { p };
        Vec2::new(self.f / self.aspect * v.x, -self.f * v.y) / -v.z
    }
}

#[test]
fn near_mirrors_take_the_guides_of_what_they_reflect() {
    let (spec, mirror) = mirror_scene();
    let camera = Camera::new(&spec);
    let mut bed = Bed::with(spec);
    let g = guides(&mut bed);
    let n = mirror.normal();
    let mirrored_up = Vec3::Y - 2.0 * Vec3::Y.dot(n) * n;
    let (mut floor_diffuse, mut floors) = (Vec3::ZERO, 0);
    let mut reflected = Vec::new();
    let (mut to_floor, mut to_sky) = (0, 0);
    for i in 0..g.depth.len() {
        let (dir, _) = camera.pixel(i);
        let diffuse = rgb(g.diffuse_albedo[i]);
        let nr = g.normal_roughness[i];
        match trace(&mirror, camera.eye, dir) {
            Ray::Floor => {
                floor_diffuse += diffuse;
                floors += 1;
            }
            Ray::MirrorToFloor { .. } => {
                to_floor += 1;
                assert!((rgb(nr) - mirrored_up).length() < 1e-2, "pixel {i}: {nr:?}");
                assert!((nr[3] - FLOOR_ROUGHNESS).abs() < 1e-3, "pixel {i}: {nr:?}");
                reflected.push((i, diffuse));
            }
            Ray::MirrorToSky => {
                to_sky += 1;
                // The sky's defaults through a white metal mirror.
                assert!(
                    near(diffuse, Vec3::splat(0.5), 0.02),
                    "pixel {i}: {diffuse}"
                );
                assert_eq!(rgb(g.specular_albedo[i]), Vec3::ZERO, "pixel {i}");
                assert_eq!(nr, [0.0; 4], "pixel {i}");
            }
            Ray::Edge | Ray::Sky => {}
        }
    }
    assert!(
        floors > 100 && to_floor > 100 && to_sky > 100,
        "{floors} {to_floor} {to_sky}"
    );
    let floor_diffuse = floor_diffuse / floors as f32;
    for (i, d) in reflected {
        assert!(
            near(d, floor_diffuse, 0.05),
            "pixel {i}: {d} against {floor_diffuse}"
        );
    }
    assert_clean();
}

/// Whether the ray from `o` along `dir` meets the box `lo`..`hi`.
fn meets_box(o: Vec3, dir: Vec3, lo: Vec3, hi: Vec3) -> bool {
    let a = (lo - o) / dir;
    let b = (hi - o) / dir;
    let near = a.min(b).max_element().max(0.0);
    let far = a.max(b).min_element();
    near <= far
}

/// The tinted slab on the floor between the camera and the mirror: the mirror reflects the
/// floor through it, and the guides of those pixels show the floor through the glass.
#[test]
fn mirrors_take_the_guides_of_the_glass_they_reflect() {
    let (mut spec, mirror) = mirror_scene();
    // Turned so its 1.6 m runs along z, its bottom 1 cm above the floor.
    let center = Vec3::new(0.0, 0.5 * SLAB_THICKNESS + 0.01, 0.0);
    let half = Vec3::new(0.5, 0.5 * SLAB_THICKNESS, 0.8);
    spec.copies.push(Item {
        model: TINTED_SLAB,
        linear: Mat3::from_rotation_y(std::f32::consts::FRAC_PI_2),
        at: center,
    });
    let camera = Camera::new(&spec);
    let mut bed = Bed::with(spec);
    let g = guides(&mut bed);
    let n = mirror.normal();
    let (lo, hi) = (center - half, center + half);
    let margin = Vec3::splat(MARGIN);
    let inside = |p: Vec3| {
        (p.x - center.x).abs() < half.x - MARGIN && (p.z - center.z).abs() < half.z - MARGIN
    };
    let (mut clear, mut clears) = (Vec3::ZERO, 0);
    let mut through = Vec::new();
    for (i, &albedo) in g.diffuse_albedo.iter().enumerate() {
        let (dir, _) = camera.pixel(i);
        if meets_box(camera.eye, dir, lo - margin, hi + margin) {
            continue;
        }
        let Ray::MirrorToFloor { x1, .. } = trace(&mirror, camera.eye, dir) else {
            continue;
        };
        let r = dir - 2.0 * dir.dot(n) * n;
        let diffuse = rgb(albedo);
        if !meets_box(x1, r, lo - margin, hi + margin) {
            clear += diffuse;
            clears += 1;
            continue;
        }
        // Through the top and out of the bottom, away from the sides.
        let at = |y: f32| x1 + r * ((y - x1.y) / r.y);
        if inside(at(hi.y)) && inside(at(lo.y)) {
            through.push((i, diffuse));
        }
    }
    assert!(
        clears > 100 && through.len() > 40,
        "{clears} {}",
        through.len()
    );
    let clear = clear / clears as f32;
    // The slab's interior passes half the light over its thickness, less along a slanted
    // path and less again by the Fresnel of its faces. The refracted path is at most 0.3 m over
    // the cosine of the critical angle, 0.4 m, so about 0.4 of the light or more passes it, and
    // the faces keep most of that: a chain that stops at the glass shows black.
    for (i, d) in through {
        let ratio = (d / clear).max_element();
        assert!(
            ratio > 0.2 && ratio < 0.6,
            "pixel {i}: {d} against the clear floor's {clear}"
        );
    }
    assert_clean();
}

/// Strands that touch, side by side in the plane at `z`, 3 m wide around x = 0 and 3 m tall.
fn fence(z: f32) -> StrandRow {
    StrandRow {
        count: 51,
        first: Vec3::new(-1.5, 0.0, z),
        step: Vec3::new(0.06, 0.0, 0.0),
        along: Vec3::new(0.0, 3.0, 0.0),
        radius: 0.035,
        albedo: [0.1, 0.4, 0.8],
    }
}

/// A mirror shows the guides of the strands it reflects, which stand behind the camera.
#[test]
fn mirrors_take_the_guides_of_the_strands_they_reflect() {
    let (spec, mirror) = mirror_scene();
    let camera = Camera::new(&spec);
    let z = spec.eye.z + 1.0;
    let strands = fence(z);
    let mut bed = Bed::with(spec);
    bed.set_strands(strands);
    let g = guides(&mut bed);
    let n = mirror.normal();
    let lo = Vec3::new(MARGIN - 1.5, MARGIN, z);
    let hi = Vec3::new(1.5 - MARGIN, 3.0 - MARGIN, z);
    let mut seen = 0;
    for (i, &albedo) in g.diffuse_albedo.iter().enumerate() {
        let (dir, _) = camera.pixel(i);
        let Some((t, true)) = mirror.hit(camera.eye, dir, MARGIN) else {
            continue;
        };
        let reflected = dir - 2.0 * dir.dot(n) * n;
        if meets_box(camera.eye + dir * t, reflected, lo, hi) {
            seen += 1;
            assert!(
                near(rgb(albedo), Vec3::from(strands.albedo), 0.05),
                "pixel {i}: {albedo:?}"
            );
        }
    }
    assert!(seen > 100, "{seen}");
    assert_clean();
}

/// Clear glass shows the guides of the strands behind it.
#[test]
fn glass_takes_the_guides_of_the_strands_behind_it() {
    let center = Vec3::new(0.0, 1.0, 0.0);
    let spec = Spec {
        copies: vec![Item {
            model: GLASS_SLAB,
            linear: Mat3::from_rotation_x(std::f32::consts::FRAC_PI_2),
            at: center,
        }],
        lights: vec![Light::Directional(SUN)],
        environment: Some(SKY),
        eye: Vec3::new(0.0, 1.0, 3.0),
        target: center,
        fov_y: 0.8,
        focus: None,
    };
    let camera = Camera::new(&spec);
    let strands = fence(-1.0);
    let mut bed = Bed::with(spec);
    bed.set_strands(strands);
    let g = guides(&mut bed);
    // 4 % of the light turns back at each face.
    let behind = 0.96 * 0.96 * Vec3::from(strands.albedo);
    let face = 0.5 * SLAB_THICKNESS;
    let (lo, hi) = (Vec3::new(-0.6, 0.7, face), Vec3::new(0.6, 1.3, face));
    let mut seen = 0;
    for (i, &albedo) in g.diffuse_albedo.iter().enumerate() {
        let (dir, _) = camera.pixel(i);
        if meets_box(camera.eye, dir, lo, hi) {
            seen += 1;
            assert!(near(rgb(albedo), behind, 0.05), "pixel {i}: {albedo:?}");
        }
    }
    assert!(seen > 100, "{seen}");
    assert_clean();
}

#[test]
fn specular_motion_follows_the_mirror_image_under_camera_motion() {
    let (spec, mirror) = mirror_scene();
    let previous = Camera::new(&spec);
    let target = spec.target;
    let eye = spec.eye + Vec3::new(0.35, 0.15, -0.2);
    let mut bed = Bed::with(spec);
    let p = paths(ViewLighting::default());
    bed.accumulate(1, 0, &mut |list, f| p.record(list, f));
    bed.follow(eye, target, 1, &mut |list, f| p.record(list, f));
    let current = Camera::new(&bed.spec);
    let g = bed.guides();
    let (mut floors, mut to_floor, mut to_sky) = (0, 0, 0);
    let mut apart = 0;
    for i in 0..g.depth.len() {
        let (dir, ndc) = current.pixel(i);
        let motion = |m: [f32; 4]| Vec2::new(m[0], m[1]);
        let expected =
            |virtual_point: Vec3, point: bool| (previous.ndc(virtual_point, point) - ndc) * 0.5;
        let got = motion(g.specular_motion[i]);
        let want = match trace(&mirror, current.eye, dir) {
            Ray::Floor => {
                floors += 1;
                // Rough: the surface's own motion.
                assert_eq!(g.specular_motion[i], g.motion[i], "pixel {i}");
                continue;
            }
            // The virtual point lies along the camera ray, as far behind the mirror as the
            // reflection travels.
            Ray::MirrorToFloor { x1, t } => {
                to_floor += 1;
                expected(x1 + dir * t, true)
            }
            // A reflection of the sky moves as the sky does along the camera ray.
            Ray::MirrorToSky => {
                to_sky += 1;
                expected(dir, false)
            }
            Ray::Edge | Ray::Sky => continue,
        };
        assert!(
            (got - want).length() < 1e-3,
            "pixel {i}: {got} against {want}"
        );
        if (motion(g.motion[i]) - want).length() > 1e-2 {
            apart += 1;
        }
    }
    assert!(
        floors > 100 && to_floor > 100 && to_sky > 100,
        "{floors} {to_floor} {to_sky}"
    );
    // The mirror's own surface moves differently from its reflection.
    assert!(apart * 10 > (to_floor + to_sky) * 9, "{apart}");
    assert_clean();
}

/// Where a camera sees, in the unit sphere about `center`, what it reflects: the point of the floor
/// or, off it, the direction in the sky.
fn sphere_shows(center: Vec3, eye: Vec3, dir: Vec3) -> Option<(Vec3, f32, Option<Vec3>, Vec3)> {
    let to = eye - center;
    let b = to.dot(dir);
    let q = b * b - (to.length_squared() - 1.0);
    if q < 0.0 {
        return None;
    }
    let x = eye + dir * (-b - q.sqrt());
    let n = x - center;
    let r = dir - 2.0 * dir.dot(n) * n;
    let floor = floor_hit(x, r).filter(|&(_, reach)| reach < FLOOR_HALF - MARGIN);
    Some((x, -dir.dot(n), floor.map(|(t, _)| x + r * t), r))
}

#[test]
fn specular_motion_follows_the_image_in_a_curved_mirror() {
    let center = Vec3::new(0.0, 1.3, -1.0);
    let place = |model, at| Item {
        model,
        linear: Mat3::IDENTITY,
        at,
    };
    let spec = Spec {
        copies: vec![place(FLOOR, Vec3::ZERO), place(MIRROR_SPHERE, center)],
        lights: vec![Light::Directional(SUN)],
        environment: Some(SKY),
        eye: Vec3::new(0.0, 1.3, 2.5),
        target: center,
        fov_y: 0.7,
        focus: None,
    };
    let previous = Camera::new(&spec);
    let eye = spec.eye + Vec3::new(0.04, 0.02, -0.02);
    let target = spec.target;
    let mut bed = Bed::with(spec);
    let p = paths(ViewLighting::default());
    bed.accumulate(1, 0, &mut |list, f| p.record(list, f));
    bed.follow(eye, target, 1, &mut |list, f| p.record(list, f));
    let current = Camera::new(&bed.spec);
    let g = bed.guides();
    let (mut to_floor, mut to_sky) = (0, 0);
    let (mut worst, mut sum, mut flat_sum, mut own_sum) = (0f32, 0.0, 0.0, 0.0);
    for (i, &[du, dv, ..]) in g.specular_motion.iter().enumerate() {
        let (dir, ndc) = current.pixel(i);
        let Some((x, cos, point, r)) = sphere_shows(center, current.eye, dir) else {
            continue;
        };
        if cos < 0.2 {
            continue;
        }
        // How far off the reflection is that the last camera saw at `at`.
        let (u, w) = r.any_orthonormal_pair();
        let miss = |at: Vec2| {
            let (_, _, p, d) = sphere_shows(center, previous.eye, previous.dir(at))?;
            match (point, p) {
                (Some(a), Some(b)) => Some(Vec2::new(b.x - a.x, b.z - a.z)),
                (None, None) => Some(Vec2::new(d.dot(u), d.dot(w))),
                _ => None,
            }
        };
        // Newton's method, from the last frame's pixel of the mirror's own point.
        let own = previous.ndc(x, true);
        let mut at = own;
        let mut met = false;
        for _ in 0..8 {
            const STEP: f32 = 2e-3;
            let (Some(m), Some(a), Some(b), Some(c), Some(d)) = (
                miss(at),
                miss(at + Vec2::X * STEP),
                miss(at - Vec2::X * STEP),
                miss(at + Vec2::Y * STEP),
                miss(at - Vec2::Y * STEP),
            ) else {
                met = false;
                break;
            };
            let step =
                Mat2::from_cols((a - b) / (2.0 * STEP), (c - d) / (2.0 * STEP)).inverse() * m;
            at -= step;
            met = step.length() < 1e-4;
        }
        if !met {
            continue;
        }
        let flat = match point {
            Some(p) => {
                to_floor += 1;
                previous.ndc(x + dir * (p - x).length(), true)
            }
            None => {
                to_sky += 1;
                previous.ndc(dir, false)
            }
        };
        let got = Vec2::new(du, dv);
        let error = (got - (at - ndc) * 0.5).length();
        worst = worst.max(error);
        sum += error;
        flat_sum += (flat - at).length() * 0.5;
        own_sum += (own - at).length() * 0.5;
    }
    let seen = (to_floor + to_sky) as f32;
    let figures = format!(
        "{to_floor} floor, {to_sky} sky; mean error {}, worst {worst}; as a flat mirror {}, as its own surface {}",
        sum / seen,
        flat_sum / seen,
        own_sum / seen
    );
    log::info!("{figures}");
    assert!(to_floor > 100 && to_sky > 100, "{figures}");
    // The scene tells a curved mirror from a flat one and from a surface that shows only itself.
    assert!(flat_sum > 2e-3 * seen && own_sum > 2e-3 * seen, "{figures}");
    assert!(worst < 1e-3, "{figures}");
    assert_clean();
}

/// One frame of `bed` from `eye` toward `target` with no camera cut; whether the view's history
/// resets.
fn history_frame(bed: &mut Bed, eye: Vec3, target: Vec3) -> bool {
    let mut reset = None;
    bed.follow(eye, target, 0, &mut |_, f| {
        reset = Some(f.target.begin(f.lighting, &f.desc));
    });
    reset.unwrap()
}

#[test]
fn history_resets_on_each_of_its_sources() {
    let mut bed = Bed::new(Analytic::SunAndGround);
    let frame = history_frame;
    let eye = bed.spec.eye;
    let target = bed.spec.target;
    assert!(frame(&mut bed, eye, target), "the view's first frame");
    assert!(!frame(&mut bed, eye, target));
    // A fast camera, or a slow one over a long frame, moves far between frames without a cut.
    let eye = eye + Vec3::new(10.0, 0.0, 0.0);
    assert!(!frame(&mut bed, eye, target), "a long move");
    let target = eye + Mat3::from_rotation_y(1.2) * (target - eye);
    assert!(!frame(&mut bed, eye, target), "a sharp turn");
    bed.lighting.reset_history();
    assert!(frame(&mut bed, eye, target), "a lighting reset");
    assert!(
        !frame(&mut bed, eye, target),
        "a lighting reset lasts one frame"
    );
    bed.lighting.reset_history();
    bed.follow(eye, target, 0, &mut |_, _| {});
    assert!(
        frame(&mut bed, eye, target),
        "a lighting reset before a frame that does not render the view"
    );
    assert!(!frame(&mut bed, eye, target));
    // `accumulate` cuts the camera on its first frame.
    let mut reset = false;
    bed.accumulate(1, 0, &mut |_, f| {
        reset = f.target.begin(f.lighting, &f.desc);
    });
    assert!(reset, "a camera cut");
    assert!(!frame(&mut bed, eye, target));
    let mut reset = false;
    bed.follow(eye, target, 0, &mut |_, f| {
        let desc = ViewDesc {
            output_extent: f.desc.output_extent + 1,
            ..f.desc
        };
        reset = f.target.begin(f.lighting, &desc);
    });
    assert!(reset, "a new output extent");
    assert_clean();
}
