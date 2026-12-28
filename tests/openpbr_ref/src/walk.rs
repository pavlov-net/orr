//! A CPU reference of the real-time subsurface walk on analytic shapes.
//!
//! A walk enters along the transmission of adobe's BSDF from the view, weighted as the BSDF
//! weighs that direction; it steps through the interior medium adobe maps from the
//! subsurface parameters, one walk per color channel, distances by the channel's extinction
//! and directions by Henyey-Greenstein; it leaves at the first boundary it reaches as Lambert
//! reflection on the boundary's normal, as OpenPBR scales the subsurface by the layers above it
//! at the view alone. Lengths are in m.

use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::sync::OnceLock;

use orr_math::DVec3;
use shader_math::stats::Rng;

use crate::microsurface::{Dielectric, Smith, plain_dielectric};
use crate::{Bsdf, Inputs, Reference, in_parallel};

fn to_world(l: DVec3, n: DVec3) -> DVec3 {
    let (t, b) = n.any_orthonormal_pair();
    t * l.x + b * l.y + n * l.z
}

fn to_local(w: DVec3, n: DVec3) -> DVec3 {
    let (t, b) = n.any_orthonormal_pair();
    DVec3::new(w.dot(t), w.dot(b), w.dot(n))
}

/// The generator of walk `i` of a run seeded with `seed`.
pub fn rng(seed: u64, i: u64) -> Rng {
    Rng::new(seed ^ i.wrapping_mul(0xD1B5_4A32_D192_ED03))
}

#[derive(Clone, Copy, Debug)]
pub enum Shape {
    /// The slab from z = 0 down to z = -thickness, unbounded in x and y.
    Slab { thickness: f64 },
    /// The sphere of `radius` around the origin.
    Sphere { radius: f64 },
    /// The cube of side `side` around the origin.
    Cube { side: f64 },
}

impl Shape {
    /// Whether the box about the shape holds point `p`.
    fn box_holds(self, p: DVec3) -> bool {
        let half = match self {
            Shape::Slab { .. } => return true,
            Shape::Sphere { radius } => radius,
            Shape::Cube { side } => 0.5 * side,
        };
        p.abs().max_element() <= half * (1.0 + 1e-9)
    }

    /// Distance from inside point `p` along unit `w` to the boundary, and the outward normal
    /// there.
    pub fn exit(self, p: DVec3, w: DVec3) -> (f64, DVec3) {
        match self {
            Shape::Slab { thickness } => {
                if w.z > 0.0 {
                    ((-p.z / w.z).max(0.0), DVec3::Z)
                } else if w.z < 0.0 {
                    (((-thickness - p.z) / w.z).max(0.0), DVec3::NEG_Z)
                } else {
                    (f64::INFINITY, DVec3::Z)
                }
            }
            Shape::Sphere { radius } => {
                let b = p.dot(w);
                let c = p.length_squared() - radius * radius;
                let t = (-b + (b * b - c).max(0.0).sqrt()).max(0.0);
                (t, (p + w * t).normalize())
            }
            Shape::Cube { side } => {
                let t = (DVec3::splat(0.5 * side).copysign(w) - p) / w;
                let t = DVec3::select(w.cmpeq(DVec3::ZERO), DVec3::INFINITY, t);
                let axis = t.min_position();
                (t[axis].max(0.0), DVec3::AXES[axis] * w[axis].signum())
            }
        }
    }
}

/// The IOR of the base of `inputs` in vacuum, its specular weight applied as a change of IOR
/// (adobe's `openpbr_apply_specular_weight_to_ior`).
pub fn base_ior(inputs: &Inputs) -> f64 {
    let ior = f64::from(inputs.specular_ior);
    let f0 = ((ior - 1.0) / (ior + 1.0)).powi(2) * f64::from(inputs.specular_weight);
    let r = f0.min(0.9999).sqrt();
    let external = (1.0 + r) / (1.0 - r);
    if ior < 1.0 { 1.0 / external } else { external }
}

/// A homogeneous interior medium.
#[derive(Clone, Copy, Debug)]
pub struct Medium {
    /// 1/m.
    pub extinction: DVec3,
    pub albedo: DVec3,
    pub anisotropy: f64,
    /// The surface's IOR against the outside's. Above 1 it reflects walks back by Fresnel, each
    /// reflection one step; at 1 they leave at the first boundary they reach.
    pub surface_ior: f64,
}

impl Medium {
    /// adobe's interior medium of `inputs`.
    pub fn of(inputs: &Inputs) -> Self {
        let mut r = Reference::new();
        r.prepare(inputs, [0.0, 0.0, 1.0]);
        let v = r.volume();
        Self {
            extinction: DVec3::from_array(v.extinction.map(f64::from)),
            albedo: DVec3::from_array(v.albedo.map(f64::from)),
            anisotropy: f64::from(v.anisotropy),
            surface_ior: 1.0,
        }
    }
}

/// The cosine between a direction and its Henyey-Greenstein `g` scatter, for uniform `u`.
pub fn hg_cosine(g: f64, u: f64) -> f64 {
    if g.abs() < 1e-3 {
        1.0 - 2.0 * u
    } else {
        let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u);
        ((1.0 + g * g - s * s) / (2.0 * g)).clamp(-1.0, 1.0)
    }
}

/// A direction at cosine `c` to unit `axis`, evenly around it.
fn around(axis: DVec3, c: f64, rng: &mut Rng) -> DVec3 {
    let sine = (1.0 - c * c).max(0.0).sqrt();
    let phi = TAU * rng.f64();
    to_world(DVec3::new(sine * phi.cos(), sine * phi.sin(), c), axis).normalize()
}

/// A direction scattered from unit `w` by Henyey-Greenstein `g`.
fn sample_hg(w: DVec3, g: f64, rng: &mut Rng) -> DVec3 {
    let c = hg_cosine(g, rng.f64());
    around(w, c, rng)
}

/// The mean of `count` estimates over threads, each thread holding state from `make`.
fn mean_of<S>(
    count: usize,
    seed: u64,
    make: &(impl Fn() -> S + Sync),
    estimate: impl Fn(&mut S, &mut Rng) -> DVec3 + Sync,
) -> DVec3 {
    let chunks = 256;
    let per = count.div_ceil(chunks);
    let sums = in_parallel(chunks, make, |state, i| {
        let mut rng = rng(seed, i as u64);
        (0..per).map(|_| estimate(state, &mut rng)).sum::<DVec3>()
    });
    sums.into_iter().sum::<DVec3>() / (per * chunks) as f64
}

/// Where a walk leaves through a shape's boundary.
pub struct WalkExit {
    pub point: DVec3,
    /// The boundary's outward normal there.
    pub normal: DVec3,
    /// The walk's direction as it reaches the boundary.
    pub dir: DVec3,
    pub throughput: f64,
    /// The scatter the walk's last step started from and the direction the walk reached it
    /// along, where that step started from a scatter.
    pub last: Option<(DVec3, DVec3)>,
    /// Whether the walk scattered at all.
    pub scattered: bool,
}

/// Where channel `c`'s walk from `p` along unit `w` inside `shape` leaves through the boundary.
/// `None` when the walk is absorbed, or still inside after `max_steps` steps.
pub fn walk_exit(
    shape: Shape,
    medium: &Medium,
    c: usize,
    mut p: DVec3,
    mut w: DVec3,
    max_steps: u32,
    rng: &mut Rng,
) -> Option<WalkExit> {
    let (sigma, albedo) = (medium.extinction[c], medium.albedo[c]);
    let mut throughput = 1.0;
    let mut last = None;
    let mut scattered = false;
    for _ in 0..max_steps {
        let t = -(1.0 - rng.f64()).ln() / sigma;
        let (tb, nb) = shape.exit(p, w);
        if t >= tb {
            let cosine = w.dot(nb);
            let ior = medium.surface_ior;
            if ior == 1.0 || rng.f64() >= fresnel(1.0 / ior, cosine) {
                return Some(WalkExit {
                    point: p + w * tb,
                    normal: nb,
                    dir: w,
                    throughput,
                    last,
                    scattered,
                });
            }
            p += w * tb;
            w = (w - nb * (2.0 * cosine)).normalize();
            last = None;
            continue;
        }
        p += w * t;
        throughput *= albedo;
        // Russian roulette keeps long, dim walks cheap without bias.
        if throughput < 0.05 {
            if rng.f64() >= throughput / 0.05 {
                return None;
            }
            throughput = 0.05;
        }
        last = Some((p, w));
        scattered = true;
        w = sample_hg(w, medium.anisotropy, rng);
    }
    None
}

/// [`walk_exit`]'s outward normal and throughput.
pub fn walk_channel(
    shape: Shape,
    medium: &Medium,
    c: usize,
    p: DVec3,
    w: DVec3,
    max_steps: u32,
    rng: &mut Rng,
) -> Option<(DVec3, f64)> {
    walk_exit(shape, medium, c, p, w, max_steps, rng).map(|e| (e.normal, e.throughput))
}

/// Henyey-Greenstein's density of `g` at cosine `c`, per steradian.
fn hg(g: f64, c: f64) -> f64 {
    (1.0 - g * g) / (4.0 * PI * (1.0 + g * g - 2.0 * g * c).powf(1.5))
}

/// The direction inside a smooth surface of outward normal `n`, `ior` times the outside's,
/// that refracts out along unit `out`.
fn inside_toward(n: DVec3, ior: f64, out: DVec3) -> DVec3 {
    let (cos, eta) = (n.dot(out), 1.0 / ior);
    let t = (1.0 - eta * eta * (1.0 - cos * cos)).sqrt();
    (out * eta - n * (eta * cos - t)).normalize()
}

/// What reaches a walk's exit: a directional light with nothing in its way but the shape
/// (unit direction toward it and illuminance), the same over a disc of angular `radius`, or
/// uniform radiance from every direction.
#[derive(Clone, Copy, Debug)]
pub enum Light {
    Sun {
        direction: DVec3,
        illuminance: DVec3,
    },
    Disc {
        direction: DVec3,
        illuminance: DVec3,
        radius: f64,
    },
    Uniform {
        radiance: DVec3,
    },
}

impl Light {
    /// A sun's or a disc's direction and illuminance; a disc's next-event estimates take it at
    /// its center.
    fn sun(self) -> Option<(DVec3, DVec3)> {
        match self {
            Light::Sun {
                direction,
                illuminance,
            }
            | Light::Disc {
                direction,
                illuminance,
                ..
            } => Some((direction, illuminance)),
            Light::Uniform { .. } => None,
        }
    }
}

/// Walks of one material in one shape.
pub struct Walks<'a> {
    pub inputs: &'a Inputs,
    pub shape: Shape,
    pub medium: Medium,
    /// Steps before a walk is dropped.
    pub max_steps: u32,
}

impl<'a> Walks<'a> {
    /// Walks of `inputs`, which has no coat: the exit leaves out a coat's color.
    pub fn new(inputs: &'a Inputs, shape: Shape) -> Self {
        assert_eq!(inputs.coat_weight, 0.0);
        Self {
            inputs,
            shape,
            medium: Medium::of(inputs),
            max_steps: u32::MAX,
        }
    }

    /// One estimate of the radiance toward `view` (unit) at boundary point `p0` with outward
    /// normal `n0` under `light`: one walk per channel.
    pub fn radiance(
        &self,
        bsdf: &mut Reference,
        p0: DVec3,
        n0: DVec3,
        view: DVec3,
        light: Light,
        rng: &mut Rng,
    ) -> DVec3 {
        let mut out = DVec3::ZERO;
        let local_view = to_local(view, n0);
        if local_view.z <= 1e-4 {
            return out;
        }
        bsdf.prepare(self.inputs, local_view.as_vec3().to_array());
        // One sample of the BSDF, which enters with its weight or carries none of the walks'.
        let u = [rng.f32(), rng.f32(), rng.f32()];
        let Some(s) = bsdf.sample(u).filter(|s| s.wi[2] < 0.0) else {
            return out;
        };
        let entry = to_world(DVec3::from_array(s.wi.map(f64::from)), n0).normalize();
        let weight = DVec3::from_array(s.weight.map(f64::from));
        for c in 0..3 {
            let Some((n, throughput)) =
                walk_channel(self.shape, &self.medium, c, p0, entry, self.max_steps, rng)
            else {
                continue;
            };
            let exit = match light.sun() {
                Some((direction, illuminance)) => {
                    let cos = n.dot(direction);
                    if cos > 0.0 {
                        cos / PI * illuminance[c]
                    } else {
                        0.0
                    }
                }
                None => uniform_radiance(light)[c],
            };
            out[c] = weight[c] * throughput * exit;
        }
        out
    }

    /// The mean of [`Self::radiance`] over `count` estimates, each at a boundary point, its
    /// outward normal and the view there from `point`.
    pub fn mean(
        &self,
        count: usize,
        light: Light,
        seed: u64,
        point: impl Fn(&mut Rng) -> (DVec3, DVec3, DVec3) + Sync,
    ) -> DVec3 {
        mean_of(count, seed, &Reference::new, |bsdf, rng| {
            let (p, n, v) = point(rng);
            self.radiance(bsdf, p, n, v, light, rng)
        })
    }
}

/// The throughput that walks entered at the slab's top along unit `dir` carry out through
/// the top, per channel, over `walks` walks of at most `max_steps` steps.
pub fn top_exit(
    thickness: f64,
    medium: &Medium,
    dir: DVec3,
    walks: usize,
    max_steps: u32,
    seed: u64,
) -> DVec3 {
    let shape = Shape::Slab { thickness };
    mean_of(walks, seed, &|| (), |_, rng| {
        let mut sum = DVec3::ZERO;
        for c in 0..3 {
            if let Some((n, t)) = walk_channel(shape, medium, c, DVec3::ZERO, dir, max_steps, rng)
                && n.z > 0.0
            {
                sum[c] += t;
            }
        }
        sum
    })
}

/// Fresnel reflectance of a smooth interface at incidence cosine `c`, where the far side's IOR
/// is `eta` times the near side's.
pub fn fresnel(eta: f64, c: f64) -> f64 {
    let s2 = (1.0 - c * c) / (eta * eta);
    if s2 >= 1.0 {
        return 1.0;
    }
    let t = (1.0 - s2).sqrt();
    let rs = (c - eta * t) / (c + eta * t);
    let rp = (t - eta * c) / (t + eta * c);
    0.5 * (rs * rs + rp * rp)
}

/// Uniform light's radiance, and none of any other.
fn uniform_radiance(light: Light) -> DVec3 {
    match light {
        Light::Uniform { radiance } => radiance,
        _ => DVec3::ZERO,
    }
}

/// The interior of a dielectric holding `medium`, in air, with the real-time walk's rules: the
/// camera's ray refracts in, the walk reflects back or refracts out wherever it meets the surface,
/// by Fresnel where the surface is smooth and by Heitz et al.'s walk between its microfacets where
/// it is rough ([`Dielectric`]), its way out sees uniform light as it is, and a sun as Lambert
/// reflection on the outward normal times the Fresnel transmission from the sun over that
/// transmission's cosine-weighted mean, the exit lobe, but where the walk never scattered: the
/// camera's ray passed through, and its way out meets a sun only along itself. With `exact_sun` a
/// rough surface lets a sun in as the reference does, by what it passes from inside wherever the walk
/// meets it, and a smooth one lets a disc in where the walk's way out points into it. With
/// `conditioned` a way out weighs a sun by the exit lobe conditioned on the walk's last scatter
/// (`DielectricWalks::conditioned`), and one that no scatter started lets a sun in as `exact_sun`
/// does.
pub struct DielectricWalks {
    pub shape: Shape,
    pub medium: Medium,
    /// The surface's GGX roughness; 0 for a smooth surface.
    pub roughness: f64,
    pub exact_sun: bool,
    pub conditioned: bool,
    /// `DielectricWalks::scattered` at even steps of the cosine, from -1 to 1.
    pub ways_out: OnceLock<Vec<f64>>,
}

impl DielectricWalks {
    /// The rough surface, whose IOR on its normal's far side is `eta` times that on its near side.
    fn surface(&self, eta: f64) -> Dielectric<impl Fn(f64) -> f64> {
        plain_dielectric([self.roughness * self.roughness; 2], eta)
    }

    /// The rough surface seen from inside, in the frame of its inward normal.
    fn inner_surface(&self) -> Dielectric<impl Fn(f64) -> f64> {
        self.surface(1.0 / self.medium.surface_ior)
    }

    /// The Fresnel transmission from a sun at cosine `cos` over its cosine-weighted mean: the
    /// real-time way out's weight of a sun.
    fn exit_lobe(&self, cos: f64) -> f64 {
        (1.0 - fresnel(self.medium.surface_ior, cos)) / self.exit_mean()
    }

    /// The Fresnel transmission from outside's cosine-weighted mean.
    fn exit_mean(&self) -> f64 {
        let ior = self.medium.surface_ior;
        (0..16)
            .map(|i| 1.0 - fresnel(ior, ((f64::from(i) + 0.5) / 16.0).sqrt()))
            .sum::<f64>()
            / 16.0
    }

    /// The exit lobe of a smooth surface seen from inside, at cosine `cos` to its normal: the
    /// Fresnel transmission out times the cosine, over its integral over the hemisphere inside,
    /// which is the outside's over the IOR squared.
    fn inner_lobe(&self, cos: f64) -> f64 {
        let ior = self.medium.surface_ior;
        (1.0 - fresnel(1.0 / ior, cos)) * cos * ior * ior / (PI * self.exit_mean())
    }

    /// The mean of [`Self::inner_lobe`] over the directions the phase function scatters light into
    /// that travels at cosine `into` to the surface's outward normal.
    fn scattered(&self, into: f64) -> f64 {
        const COSINES: usize = 512;
        let ways = self.ways_out.get_or_init(|| {
            let (steps, turns) = (300, 128);
            let end = if self.medium.surface_ior > 1.0 {
                (1.0 / self.medium.surface_ior).asin()
            } else {
                FRAC_PI_2
            };
            (0..=COSINES)
                .map(|i| {
                    let into = 2.0 * i as f64 / COSINES as f64 - 1.0;
                    let sine_into = (1.0 - into * into).max(0.0).sqrt();
                    (0..steps)
                        .map(|k| {
                            let angle = (f64::from(k) + 0.5) / f64::from(steps) * end;
                            let (sine, cos) = angle.sin_cos();
                            let ring: f64 = (0..turns)
                                .map(|k| {
                                    let turn = TAU * (f64::from(k) + 0.5) / f64::from(turns);
                                    let c = into * cos + sine_into * sine * turn.cos();
                                    hg(self.medium.anisotropy, c)
                                })
                                .sum();
                            ring / f64::from(turns) * TAU * self.inner_lobe(cos) * sine
                        })
                        .sum::<f64>()
                        * end
                        / f64::from(steps)
                })
                .collect()
        });
        let at = (into.clamp(-1.0, 1.0) + 1.0) * 0.5 * COSINES as f64;
        let i = (at as usize).min(COSINES - 1);
        ways[i] + (ways[i + 1] - ways[i]) * (at - i as f64)
    }

    /// What the exit lobe of channel `c`'s way out `e` is weighed by toward a sun along `s`,
    /// where the walk's last step started from the scatter at `at` reached along `into`: the
    /// density with which that scatter sends the walk out through the plane of the way out toward
    /// `s`, over the exit lobe toward `s` and the lobe's mean over the ways the scatter sends light,
    /// times the lobe at the walk's own way over the step's transmittance there. Where the surface
    /// is that plane, the weighed lobe is on average what the scatter sends out. The plane counts
    /// inside the box about the shape ([`Self::in_box`]).
    fn conditioned(
        &self,
        c: usize,
        e: &WalkExit,
        at: DVec3,
        into: DVec3,
        s: DVec3,
        rng: &mut Rng,
    ) -> f64 {
        let m = &self.medium;
        let n = e.normal;
        let toward = inside_toward(n, m.surface_ior, s);
        let (cos_toward, cos_own) = (toward.dot(n), e.dir.dot(n));
        let depth = (e.point - at).dot(n);
        let (g, sigma) = (m.anisotropy, m.extinction[c]);
        hg(g, into.dot(toward)) / self.scattered(into.dot(n))
            * (-sigma * depth * (1.0 / cos_toward - 1.0 / cos_own)).exp()
            * cos_own
            / cos_toward
            * self.in_box(at, n, depth, toward, rng)
    }

    /// What a scatter at `at`, `depth` below the plane of outward normal `n`, is weighed by toward
    /// a sun whose light reaches it from the plane against `toward`: 0 where the light crosses the
    /// plane out of the box about the shape, else one over the exit lobe's chance of leaving
    /// through the plane's part in the box, from the draws of the lobe it takes.
    fn in_box(&self, at: DVec3, n: DVec3, depth: f64, toward: DVec3, rng: &mut Rng) -> f64 {
        const BOX_DRAWS: u32 = 16;
        if !self.shape.box_holds(at + toward * (depth / toward.dot(n))) {
            return 0.0;
        }
        let ior = self.medium.surface_ior;
        let mut draws = 1;
        for _ in 0..BOX_DRAWS {
            let z = rng.f64().sqrt();
            if rng.f64() < fresnel(ior, z) {
                continue;
            }
            let way = inside_toward(n, ior, around(n, z, rng));
            if self.shape.box_holds(at + way * (depth / way.dot(n))) {
                break;
            }
            draws += 1;
        }
        f64::from(draws)
    }

    /// One estimate, one walk per channel, of the radiance toward `view` at boundary point
    /// `p0` with outward normal `n0` that crosses the surface from inside.
    pub fn radiance(
        &self,
        p0: DVec3,
        n0: DVec3,
        view: DVec3,
        light: Light,
        rng: &mut Rng,
    ) -> DVec3 {
        if self.roughness > 0.0 {
            return self.rough_radiance(p0, n0, view, light, rng);
        }
        assert!(
            !(self.exact_sun && matches!(light, Light::Sun { .. })),
            "a smooth surface lets only a disc in along its way out"
        );
        let c0 = n0.dot(view);
        let ior = self.medium.surface_ior;
        let eta = 1.0 / ior;
        let cos_t = (1.0 - eta * eta * (1.0 - c0 * c0)).sqrt();
        let entry = (-view * eta + n0 * (eta * c0 - cos_t)).normalize();
        let weight = 1.0 - fresnel(ior, c0);
        let mut out = DVec3::ZERO;
        for c in 0..3 {
            let Some(e) = walk_exit(self.shape, &self.medium, c, p0, entry, u32::MAX, rng) else {
                continue;
            };
            let n = e.normal;
            let exit = match light {
                Light::Disc {
                    direction,
                    illuminance,
                    radius,
                } if self.exact_sun || (self.conditioned && e.last.is_none()) => {
                    let cosine = e.dir.dot(n);
                    let t = (1.0 - ior * ior * (1.0 - cosine * cosine)).sqrt();
                    let out = (e.dir * ior + n * (t - ior * cosine)).normalize();
                    if out.dot(direction) > radius.cos() {
                        illuminance[c] / (PI * radius.sin().powi(2))
                    } else {
                        0.0
                    }
                }
                Light::Uniform { radiance } => radiance[c],
                _ => {
                    let (direction, illuminance) = light.sun().unwrap();
                    let cos = n.dot(direction);
                    let lobe = if cos > 0.0 {
                        self.exit_lobe(cos) * cos / PI * illuminance[c]
                    } else {
                        0.0
                    };
                    match (self.conditioned, e.last) {
                        (false, _) if e.scattered => lobe,
                        (true, Some((at, into))) if lobe > 0.0 => {
                            lobe * self.conditioned(c, &e, at, into, direction, rng)
                        }
                        _ => 0.0,
                    }
                }
            };
            out[c] = weight * e.throughput * exit;
        }
        out
    }

    /// [`Self::radiance`] through a rough surface: the camera's ray enters where a walk
    /// between its microfacets from the view passes it.
    fn rough_radiance(
        &self,
        p0: DVec3,
        n0: DVec3,
        view: DVec3,
        light: Light,
        rng: &mut Rng,
    ) -> DVec3 {
        let entry = self
            .surface(self.medium.surface_ior)
            .scatter(to_local(view, n0), rng);
        let Some(entry) = entry.filter(|wi| wi.z < 0.0) else {
            return DVec3::ZERO;
        };
        let entry = to_world(entry, n0).normalize();
        DVec3::from_array([0, 1, 2].map(|c| self.rough_walk(c, p0, entry, light, rng)))
    }

    /// What channel `c`'s walk from `p` along unit `w` carries out through the rough surface
    /// under `light`, scattered between the surface's microfacets wherever it meets it.
    fn rough_walk(&self, c: usize, mut p: DVec3, mut w: DVec3, light: Light, rng: &mut Rng) -> f64 {
        let surface = self.inner_surface();
        let (sigma, albedo) = (self.medium.extinction[c], self.medium.albedo[c]);
        let mut throughput = 1.0;
        let mut out = 0.0;
        // The direction the walk reached the scatter its step started from along and the walk's
        // throughput there, where its step started from one.
        let mut last: Option<(DVec3, f64)> = None;
        loop {
            let t = -(1.0 - rng.f64()).ln() / sigma;
            let (tb, nb) = self.shape.exit(p, w);
            if t >= tb {
                p += w * tb;
                let view = to_local(-w, -nb);
                let left = if let Some((direction, illuminance)) = light.sun()
                    && (self.exact_sun || (self.conditioned && last.is_none()))
                    && nb.dot(direction) > 0.0
                {
                    let sun = to_local(direction, -nb);
                    let (passed, left) = surface.scatter_toward(view, sun, rng);
                    out += throughput * passed * illuminance[c];
                    left
                } else {
                    surface.scatter(view, rng)
                };
                let Some(wi) = left else {
                    return out;
                };
                if wi.z < 0.0 {
                    if let Some((direction, illuminance)) = light.sun()
                        && self.conditioned
                    {
                        let leaves = out + throughput * uniform_radiance(light)[c];
                        // The surface takes the sun of a step no scatter started.
                        let Some((into, scattered)) = last else {
                            return leaves;
                        };
                        // A smooth surface's exit lobe holds none of the ways past the critical
                        // angle, where the draws would be many.
                        let lobe = self.inner_lobe(w.dot(nb));
                        if lobe == 0.0 {
                            return leaves;
                        }
                        // Fresh draws from here until one leaves, as many as one over the chance
                        // that a draw leaves on average.
                        let mut draws = 1.0;
                        while !surface.scatter(view, rng).is_some_and(|wi| wi.z < 0.0) {
                            draws += 1.0;
                        }
                        // The scatter's light through the plane over the step's transmittance, the
                        // share of it that the lobe gives over the lobe's mean.
                        let depth = tb * w.dot(nb);
                        let at = p - w * tb;
                        let plane = self.through_plane(c, at, into, nb, depth, direction, rng);
                        let density = self.scattered(into.dot(nb)) * (-sigma * tb).exp();
                        let step = scattered * lobe / density;
                        return leaves + draws * step * plane * illuminance[c];
                    }
                    return out
                        + throughput
                            * match light.sun() {
                                None => uniform_radiance(light)[c],
                                Some(_) if self.exact_sun => 0.0,
                                Some((direction, illuminance)) => {
                                    let cos = nb.dot(direction);
                                    if cos > 0.0 {
                                        self.exit_lobe(cos) * cos / PI * illuminance[c]
                                    } else {
                                        0.0
                                    }
                                }
                            };
                }
                w = to_world(wi, -nb).normalize();
                last = None;
                continue;
            }
            p += w * t;
            throughput *= albedo;
            if throughput < 0.05 {
                if rng.f64() >= throughput / 0.05 {
                    return out;
                }
                throughput = 0.05;
            }
            last = Some((w, throughput));
            w = sample_hg(w, self.medium.anisotropy, rng);
        }
    }

    /// One estimate of what channel `c`'s walk from a scatter `depth` below the plane of the rough
    /// surface's outward normal `n`, reached along `into`, carries out through that plane toward a
    /// sun along `s` on its next step, unit illuminance: a way in from the sun, through a visible
    /// normal seen from it or, for a share of the draws, evenly over the hemisphere, where the
    /// multiple scattering's transmission reaches too, and what the surface passes from inside
    /// along that way.
    #[allow(clippy::too_many_arguments)]
    fn through_plane(
        &self,
        c: usize,
        at: DVec3,
        into: DVec3,
        n: DVec3,
        depth: f64,
        s: DVec3,
        rng: &mut Rng,
    ) -> f64 {
        const EVEN: f64 = 0.1;
        let sl = to_local(s, n);
        if sl.z <= 0.0 {
            return 0.0;
        }
        let ior = self.medium.surface_ior;
        let surface = Smith([self.roughness * self.roughness; 2]);
        let r = if rng.f64() < EVEN {
            let (z, phi) = (rng.f64(), TAU * rng.f64());
            let sine = (1.0 - z * z).max(0.0).sqrt();
            DVec3::new(sine * phi.cos(), sine * phi.sin(), -z)
        } else {
            let h = surface.visible_normal(sl, [rng.f64(), rng.f64()]);
            let sh = sl.dot(h);
            let eta = 1.0 / ior;
            let k = 1.0 - eta * eta * (1.0 - sh * sh);
            -sl * eta + h * (eta * sh - k.sqrt())
        };
        // The density of the way in as the sun refracted through a visible normal.
        let visible = surface.refracted(sl, r, ior).map_or(0.0, |(_, d)| d);
        let pdf = EVEN / TAU + (1.0 - EVEN) * visible;
        let toward = -to_world(r, n).normalize();
        let cosine = toward.dot(n);
        if cosine <= 0.0 {
            return 0.0;
        }
        let in_box = self.in_box(at, n, depth, toward, rng);
        if in_box == 0.0 {
            return 0.0;
        }
        let view = to_local(-toward, -n);
        let (f, _) = self
            .inner_surface()
            .scatter_toward(view, to_local(s, -n), rng);
        in_box
            * hg(self.medium.anisotropy, into.dot(toward))
            * (-self.medium.extinction[c] * depth / cosine).exp()
            * f
            / pdf
    }

    /// The mean of [`Self::radiance`] over `count` estimates, each at a boundary point, its
    /// outward normal and the view there from `point`.
    pub fn mean(
        &self,
        count: usize,
        light: Light,
        seed: u64,
        point: impl Fn(&mut Rng) -> (DVec3, DVec3, DVec3) + Sync,
    ) -> DVec3 {
        mean_of(count, seed, &|| (), |_, rng| {
            let (p, n, v) = point(rng);
            self.radiance(p, n, v, light, rng)
        })
    }
}

/// A dense interior's way out, conditioned on the walk's
/// last scatter, lets in what the walks' own ways out send into a sun's disc where its surface is
/// smooth, and what next-event estimation at every meeting takes where it is rough.
#[cfg(test)]
mod tests {
    use super::*;

    /// `bazelisk test //tests/openpbr_ref:openpbr_ref_slow_test` runs these.
    mod slow {
        use super::*;

        /// A rough jade slab's way out, seen from 45 degrees, weighs a sun by the walk's last
        /// scatter through the surface's plane: on a half space under a low sun opposite the view,
        /// and through a slab 0.3 m thick lit from behind, within noise of the light the surface
        /// lets in wherever a walk meets it, whose second moment is some fifteen times as large.
        #[test]
        #[ignore = "slow"]
        fn a_rough_way_out_through_the_plane_lets_in_what_every_meeting_does() {
            let medium = Medium {
                extinction: DVec3::new(7.5, 4.3, 5.9),
                albedo: DVec3::new(0.64, 0.93, 0.76),
                anisotropy: 0.3,
                surface_ior: 1.6,
            };
            let view = DVec3::new(0.0, 1.0, 1.0).normalize();
            let cases = [
                (f64::INFINITY, DVec3::new(0.0, -0.87, 0.5).normalize()),
                (0.3, DVec3::NEG_Z),
            ];
            for (i, (thickness, direction)) in cases.into_iter().enumerate() {
                let walks = |exact_sun, conditioned| DielectricWalks {
                    shape: Shape::Slab { thickness },
                    medium,
                    roughness: 0.35,
                    exact_sun,
                    conditioned,
                    ways_out: OnceLock::new(),
                };
                let sun = Light::Sun {
                    direction,
                    illuminance: DVec3::ONE,
                };
                let at = |_: &mut Rng| (DVec3::ZERO, DVec3::Z, view);
                let exact = walks(true, false).mean(32_000_000, sun, 7 + i as u64, at);
                let plane = walks(false, true).mean(8_000_000, sun, 9 + i as u64, at);
                let error = (plane / exact - 1.0).abs().max_element();
                assert!(
                    error < 0.015,
                    "slab {thickness} m, sun {direction}: through the plane {plane}, exact {exact}"
                );
            }
        }

        /// The way out of a smooth jade slab, seen from 45 degrees, under suns the plain exit lobe
        /// gets wrong: on a half space 6 % too bright under a high sun and 10 % too dark under a
        /// low one opposite the view, and through a slab 0.3 m thick lit from behind, two to three
        /// times too bright. The conditioned lobe keeps within 3 % of what the walks' ways out send
        /// into a disc of 0.1 rad on the half space; through the thin slab the walks that reflect
        /// between its faces after their last scatter leave a sun to their way out alone, which
        /// keeps 4 %.
        #[test]
        #[ignore = "slow"]
        fn a_smooth_way_out_conditioned_on_the_last_scatter_lets_in_what_the_walks_send_out() {
            let medium = Medium {
                extinction: DVec3::new(7.5, 4.3, 5.9),
                albedo: DVec3::new(0.64, 0.93, 0.76),
                anisotropy: 0.3,
                surface_ior: 1.6,
            };
            let view = DVec3::new(0.0, 1.0, 1.0).normalize();
            let sun = |x: f64, y: f64, z: f64| DVec3::new(x, y, z).normalize();
            let cases = [
                (f64::INFINITY, sun(0.0, 0.5, 0.87), 0.03),
                (f64::INFINITY, sun(0.0, -0.87, 0.5), 0.03),
                (0.3, sun(0.0, 0.0, -1.0), 0.04),
                (0.3, sun(0.0, 0.87, -0.5), 0.04),
            ];
            for (i, (thickness, direction, tolerance)) in cases.into_iter().enumerate() {
                let walks = |exact_sun, conditioned| DielectricWalks {
                    shape: Shape::Slab { thickness },
                    medium,
                    roughness: 0.0,
                    exact_sun,
                    conditioned,
                    ways_out: OnceLock::new(),
                };
                let illuminance = DVec3::ONE;
                let disc = Light::Disc {
                    direction,
                    illuminance,
                    radius: 0.1,
                };
                let sun = Light::Sun {
                    direction,
                    illuminance,
                };
                let count = 16_000_000;
                let at = |_: &mut Rng| (DVec3::ZERO, DVec3::Z, view);
                let exact = walks(true, false).mean(count, disc, 3 + i as u64, at);
                let conditioned = walks(false, true).mean(count, sun, 5 + i as u64, at);
                let error = (conditioned / exact - 1.0).abs().max_element();
                assert!(
                    error < tolerance,
                    "slab {thickness} m, sun {direction}: conditioned {conditioned}, exact {exact}"
                );
            }
        }
    }
}
