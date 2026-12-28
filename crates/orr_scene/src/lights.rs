//! Lights as the API takes them and their table records.

use bytemuck::Zeroable;
use orr_gpu::TextureIndex;
use orr_math::{DVec3, IVec3, Vec3};

use crate::LightGpu;
use crate::world::{WorldPos, render_position};

/// A light of one scene: its entry in the scene's light table, which grows to hold the highest
/// id set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LightId(pub u32);

impl LightId {
    /// No light: an unused entry of [`DiscProfile::Textured::lit_by`].
    pub const NONE: Self = Self(u32::MAX);
}

/// What a scene's light tables hold room for in a frame: state kept per light, per emissive
/// list entry, per producer entry or per producer cluster by whoever reads the tables is sized
/// from it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LightTables {
    /// Entries of the light table: every [`LightId`] set is below it.
    pub lights: u32,
    /// Entries of the emissive list, `SceneRoot::emissive_capacity`.
    pub entries: u32,
    /// Entries of the producer table, `SceneRoot::producer_capacity`.
    pub producers: u32,
    /// Clusters the set producers' batches hold between them at most, and room to spare: it
    /// grows as the tables do, and no frame's producers emit more.
    pub producer_clusters: u32,
}

/// A light. Colors are linear Rec.2020. A point, sphere or rect light without `shadows` lights
/// what lies behind other surfaces as if they were not there: only next-event estimation carries
/// it, no ray meets its body, and no shadow ray is traced toward it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Light {
    /// A distant disc, such as a sun.
    Directional(DirectionalLight),
    /// A point emitting [`intensity`](Light::Point::intensity) candela, shaped by
    /// [`shaping`](Light::Point::shaping). Only next-event estimation reaches it: no ray meets it,
    /// and its body casts no shadow.
    Point {
        /// The point in world space.
        position: DVec3,
        /// Candela.
        intensity: Vec3,
        /// How emission falls off around an axis; `None` leaves it unshaped.
        shaping: Option<Shaping>,
        /// Whether surfaces shadow it.
        shadows: bool,
    },
    /// A sphere emitting [`intensity`](Light::Sphere::intensity) candela, shaped by
    /// [`shaping`](Light::Sphere::shaping). Only the BSDF rays of paths see its body: the camera
    /// does not, and its body casts no shadow. It stays dark where f32 cannot hold its radiance,
    /// `intensity` over $\pi$ [`radius`](Light::Sphere::radius)$^2$, or `radius`$^2$ as a normal
    /// number.
    Sphere {
        /// The sphere's center in world space.
        position: DVec3,
        /// m.
        radius: f32,
        /// Candela.
        intensity: Vec3,
        /// How emission falls off around an axis; `None` leaves it unshaped.
        shaping: Option<Shaping>,
        /// Whether surfaces shadow it.
        shadows: bool,
    },
    /// A one-sided rectangle emitting [`luminance`](Light::Rect::luminance) nits towards
    /// [`edge_x`](Light::Rect::edge_x) $\times$ [`edge_y`](Light::Rect::edge_y), shaped by
    /// [`shaping`](Light::Rect::shaping). Only the BSDF rays of paths see it: the camera does not,
    /// and its body casts no shadow.
    Rect {
        /// The rectangle's center in world space.
        center: DVec3,
        /// One whole edge in world space (m), spanning half of it each way from `center`.
        edge_x: Vec3,
        /// The other whole edge, as [`edge_x`](Light::Rect::edge_x).
        edge_y: Vec3,
        /// Nits.
        luminance: Vec3,
        /// How emission falls off around an axis; `None` leaves it unshaped.
        shaping: Option<Shaping>,
        /// Whether surfaces shadow it.
        shadows: bool,
    },
}

/// A distant disc of finite size: a sun, a moon or any other.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionalLight {
    /// Unit direction from a receiver towards the light.
    pub direction_to_light: Vec3,
    /// Lux at a receiver facing the light, before the scene's medium.
    pub illuminance: Vec3,
    /// Radians, above 0.
    pub angular_radius: f32,
    /// How radiance is spread over the disc.
    pub disc: DiscProfile,
}

/// How radiance is spread over a directional light's disc.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DiscProfile {
    /// The same radiance over the whole disc.
    Uniform,
    /// Darker toward the edge, as the Sun's limb is (Neckel and Labs); the illuminance stays the
    /// light's.
    LimbDarkened,
    /// A sphere lit by up to four other directional lights ([`LightId::NONE`] = unused),
    /// with [`albedo`](DiscProfile::Textured::albedo) mapped onto the disc and
    /// [`up`](DiscProfile::Textured::up) orienting it.
    Textured {
        /// Mapped across the disc's square, top row up; [`TextureIndex::NONE`] for an albedo of 1.
        albedo: TextureIndex,
        /// World direction the map's top faces, across the disc.
        up: Vec3,
        /// The directional lights that light the sphere.
        lit_by: [LightId; 4],
    },
}

/// How a light's emission falls off around its axis, as UsdLux's `ShapingAPI` defines it. In a
/// direction $\theta$ off the axis, emission is scaled by
/// $\operatorname{lerp}(\mathit{focus\_tint}, 1, \lvert \cos \theta \rvert^{\mathit{focus}})$ and
/// by $1 - \operatorname{smoothstep}(\theta, \mathit{cone\_angle} (1 - \mathit{cone\_softness}),
/// \mathit{cone\_angle})$, and is 0 past [`cone_angle`](Shaping::cone_angle). The direction is
/// the one light leaves along: from the point of the light it leaves toward what it lights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shaping {
    /// Unit direction the light's emission centers on.
    pub axis: Vec3,
    /// Radians off the axis past which nothing is emitted.
    pub cone_angle: f32,
    /// The share of the cone, in [0, 1], over which emission falls to 0 toward its edge.
    pub cone_softness: f32,
    /// At least 0; 0 leaves emission unscaled.
    pub focus: f32,
    /// The tint emission takes off the axis, as [`Self::focus`] narrows it; straight along the axis
    /// it is unscaled.
    pub focus_tint: Vec3,
}

/// `LightGpu::kind`.
const LIGHT_DIRECTIONAL: u32 = 1;
const LIGHT_SPHERE: u32 = 2;
const LIGHT_RECT: u32 = 3;
const LIGHT_POINT: u32 = 4;

/// `LightGpu::flags`: surfaces cast no shadow from the light.
const LIGHT_UNSHADOWED: u32 = 1;

/// `EmissiveGpu::kind`.
pub(crate) const EMISSIVE_INSTANCE: u32 = 1;
pub(crate) const EMISSIVE_PRODUCER: u32 = 2;
/// `EmissiveGpu::set` of an entry that emits nothing this frame.
pub(crate) const NO_SET: u32 = !0;
/// `lights.slang` `GATHERED_CLUSTERS`: clusters an instance entry's gathered list holds.
pub(crate) const GATHERED_CLUSTERS: u32 = 16;
/// An instance entry's gathered list: its cluster ids, then their CDF (`gathered_list`).
pub(crate) type GatheredList = [u32; 2 * GATHERED_CLUSTERS as usize];
/// `InstanceGpu::first_emissive` of a copy with no emissive list entries.
pub(crate) const NO_EMISSIVE: u32 = !0;

/// The table record of `light` in the render space of the origin at `origin_cell`.
pub(crate) fn light_gpu(light: &Light, origin_cell: IVec3, cell_log2: u32) -> LightGpu {
    let mut g = LightGpu::zeroed();
    g.lit_by = [u32::MAX; 4];
    let mut place = |p: DVec3| {
        let w = WorldPos::new(p, cell_log2);
        g.cell = w.cell.to_array();
        g.offset = w.offset.to_array();
        g.position = render_position(p, origin_cell, cell_log2).to_array();
    };
    let shaping = match *light {
        Light::Directional(d) => {
            g.kind = LIGHT_DIRECTIONAL;
            g.radius = d.angular_radius;
            g.direction = d.direction_to_light.normalize().to_array();
            g.color = d.illuminance.to_array();
            match d.disc {
                DiscProfile::Uniform => g.disc = 0,
                DiscProfile::LimbDarkened => g.disc = 1,
                DiscProfile::Textured { albedo, up, lit_by } => {
                    g.disc = 2;
                    g.albedo = albedo;
                    g.up = up.to_array();
                    g.lit_by = lit_by.map(|l| l.0);
                }
            }
            None
        }
        Light::Point {
            position,
            intensity,
            shaping,
            shadows,
        } => {
            place(position);
            g.kind = LIGHT_POINT;
            g.color = intensity.to_array();
            g.flags = if shadows { 0 } else { LIGHT_UNSHADOWED };
            shaping
        }
        Light::Sphere {
            position,
            radius,
            intensity,
            shaping,
            shadows,
        } => {
            place(position);
            g.kind = LIGHT_SPHERE;
            g.radius = radius;
            g.color = intensity.to_array();
            g.flags = if shadows { 0 } else { LIGHT_UNSHADOWED };
            shaping
        }
        Light::Rect {
            center,
            edge_x,
            edge_y,
            luminance,
            shaping,
            shadows,
        } => {
            place(center);
            g.kind = LIGHT_RECT;
            g.edge_x = edge_x.to_array();
            g.edge_y = edge_y.to_array();
            g.color = luminance.to_array();
            g.flags = if shadows { 0 } else { LIGHT_UNSHADOWED };
            shaping
        }
    };
    match shaping {
        Some(s) => {
            g.direction = s.axis.normalize().to_array();
            g.cone_angle = s.cone_angle;
            g.cone_start = s.cone_angle * (1.0 - s.cone_softness);
            g.focus = s.focus;
            g.focus_tint = s.focus_tint.to_array();
        }
        // No direction lies past π off an axis, and a cone of no smooth span scales none.
        None if g.kind != LIGHT_DIRECTIONAL => {
            g.cone_angle = std::f32::consts::PI;
            g.cone_start = std::f32::consts::PI;
        }
        None => {}
    }
    g.cone_cos = angle_cos(g.cone_angle);
    g.cone_start_cos = angle_cos(g.cone_start);
    g
}

/// The cosine that `light_shaping` compares with for an angle off the axis. From $\pi$ on every
/// direction lies within it, so -2 stands below every cosine, a rounded one past -1 included;
/// below 0 none does, so 2 stands above every cosine.
fn angle_cos(angle: f32) -> f32 {
    if angle < 0.0 {
        2.0
    } else if angle >= std::f32::consts::PI {
        -2.0
    } else {
        f64::from(angle).cos() as f32
    }
}

/// What casts a shadow from `light`: whether surfaces do.
pub(crate) fn casts_shadows(light: &Light) -> bool {
    match *light {
        Light::Directional(_) => true,
        Light::Point { shadows, .. }
        | Light::Sphere { shadows, .. }
        | Light::Rect { shadows, .. } => shadows,
    }
}

/// What a scene's kernels may meet of a light: the features it brings.
fn light_features(light: &Light) -> crate::SceneFeatures {
    use crate::SceneFeatures as F;
    let (local, shaped) = match light {
        Light::Directional(_) => return F::DIRECTIONAL_LIGHTS,
        Light::Point { shaping, .. }
        | Light::Sphere { shaping, .. }
        | Light::Rect { shaping, .. } => (F::LOCAL_LIGHTS, shaping.is_some()),
    };
    let mut out = local;
    if shaped {
        out |= F::SHAPED_LIGHTS;
    }
    if !casts_shadows(light) {
        out |= F::UNSHADOWED_LIGHTS;
    }
    out
}

/// The lights a scene holds by what they bring its kernels, from what was last set for each id.
#[derive(Default)]
pub(crate) struct LightKinds {
    /// By id: the light's [`light_features`].
    set: std::collections::HashMap<u32, crate::SceneFeatures>,
    /// Per feature bit, the lights that bring it.
    counts: std::collections::HashMap<u64, u32>,
}

impl LightKinds {
    /// Records what light `id` now is.
    pub(crate) fn set(&mut self, id: u32, light: Option<&Light>) {
        let now = light.map(light_features);
        let was = match now {
            Some(f) => self.set.insert(id, f),
            None => self.set.remove(&id),
        };
        let bits = |f: Option<crate::SceneFeatures>| {
            let f = f.map_or(0, |f| f.0);
            (0..64).map(|b| 1u64 << b).filter(move |b| f & b != 0)
        };
        for b in bits(was) {
            *self.counts.get_mut(&b).expect("a counted feature") -= 1;
        }
        for b in bits(now) {
            *self.counts.entry(b).or_default() += 1;
        }
    }

    pub(crate) fn features(&self) -> crate::SceneFeatures {
        let held = self.counts.iter().filter(|(_, n)| **n > 0);
        crate::SceneFeatures(held.fold(0, |out, (&b, _)| out | b))
    }
}

/// Experiment: when cells of the world cache forget after lights change: 0 when any light's
/// brightness moves by a tenth; 1 not for a light that flickers within the range it had of late; 2
/// and only for a light that gives a hundredth of what lights a scene's focus, or lights that give a
/// tenth together.
pub static BRIGHTNESS_GATE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Experiment: the frame lights last changed in, plus one.
pub static LIGHTS_CHANGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What [`brightness_changed`] knows of one light: brightness in the unit of its kind, by its color's
/// channels added up.
#[derive(Clone, Copy)]
struct Brightness {
    now: f32,
    /// At the last frame, and at the last change that counted.
    last: f32,
    counted: f32,
    /// The range it had of late, and its mean.
    low: f32,
    high: f32,
    mean: f32,
    /// Frames since it was dark.
    lit: f32,
    /// Render space, and what `now` times its size over the distance squared lights; none for a sun.
    at: Option<([f32; 3], f32)>,
}

#[derive(Default)]
struct Brightnesses {
    lights: std::collections::BTreeMap<u32, Brightness>,
    moving: std::collections::BTreeSet<u32>,
    /// The share of the focus's light that changed of late.
    pending: f32,
}

static BRIGHTNESSES: std::sync::Mutex<Option<Brightnesses>> = std::sync::Mutex::new(None);

pub(crate) fn note_brightness(id: u32, light: &LightGpu) {
    let now = light.color.iter().sum::<f32>();
    let length = |v: [f32; 3]| Vec3::from(v).length();
    let size = if light.kind == LIGHT_RECT {
        length(light.edge_x) * length(light.edge_y)
    } else {
        1.0
    };
    let at = (light.kind != LIGHT_DIRECTIONAL).then_some((light.position, size));
    let mut all = BRIGHTNESSES.lock().unwrap();
    let all = all.get_or_insert_default();
    let held = all.lights.entry(id).or_insert(Brightness {
        now,
        last: now,
        counted: now,
        low: now,
        high: now,
        mean: now,
        lit: 0.0,
        at,
    });
    held.now = now;
    held.at = at;
    if now != held.last {
        all.moving.insert(id);
    }
}

/// Whether lights changed since the last frame so that the world cache's cells should forget. Once a
/// frame; `anew` forgets what the lights did before.
pub fn brightness_changed(focus: [f32; 3], anew: bool) -> bool {
    /// Frames that a range or a mean of late reaches back.
    const LATE: f32 = 60.0;
    let gate = BRIGHTNESS_GATE.load(std::sync::atomic::Ordering::Relaxed);
    let mut all = BRIGHTNESSES.lock().unwrap();
    let all = all.get_or_insert_default();
    if anew {
        for l in all.lights.values_mut() {
            (l.last, l.counted, l.low, l.high, l.mean) = (l.now, l.now, l.now, l.now, l.now);
        }
        all.moving.clear();
        all.pending = 0.0;
        return false;
    }
    let reach = |l: &Brightness| match l.at {
        Some((p, size)) => {
            size / (Vec3::from(p) - Vec3::from(focus))
                .length_squared()
                .max(1.0)
        }
        None => 1.0,
    };
    let rate = 1.0 - (-1.0 / LATE).exp();
    let mut changed = 0.0;
    let mut most = 0.0f32;
    let mut any = false;
    all.moving.retain(|id| {
        let l = all.lights.get_mut(id).unwrap();
        let v = l.now;
        let moved;
        if gate == 0 {
            moved = (v - l.counted).abs() > 0.1 * v.max(l.counted);
        } else {
            l.low += (l.last - l.low) * rate;
            l.high += (l.last - l.high) * rate;
            l.mean += (v - l.mean) * rate;
            let past = 0.1 * v.max(l.high) + 0.5 * (l.high - l.low);
            let dark = v < 0.1 * l.high;
            let jumped = v - l.high > past || l.low - v > past || dark && l.lit >= LATE;
            l.lit = if dark { 0.0 } else { l.lit + 1.0 };
            if jumped {
                // Kept light has followed the mean of late.
                l.counted = l.mean;
                l.mean = v;
            }
            moved = jumped
                || (l.mean - l.counted).abs()
                    > 0.2 * l.mean.max(l.counted) + 0.5 * (l.high - l.low);
            l.low = l.low.min(v);
            l.high = l.high.max(v);
        }
        if moved {
            let to = if gate == 0 { v } else { l.mean };
            let by = (to - l.counted).abs() * reach(l);
            most = most.max(by);
            changed += by;
            l.counted = to;
            any = true;
        }
        l.last = v;
        gate == 0 && l.counted != v || gate != 0 && l.high - l.low > 0.01 * l.high
    });
    if gate < 2 {
        return any;
    }
    all.pending *= 1.0 - rate;
    if !any {
        return false;
    }
    // What the changed lights gave or give, whichever is more.
    let light: f32 = all
        .lights
        .values()
        .map(|l| l.now.max(l.high) * reach(l))
        .sum();
    all.pending += changed / light.max(f32::MIN_POSITIVE);
    let much = all.pending > 0.1 || most > 0.01 * light;
    if much {
        all.pending = 0.0;
    }
    much
}
