//! The stock writer of the poses of copies whose joints sway in the wind
//! ([`SceneCompute::sway`](crate::SceneCompute::sway)).

use orr_math::{DVec3, Vec3};

use crate::InstanceRange;
use crate::shaders::wind::{WAKE_POINTS, WakeGpu, WakePoint, WindRange};

/// Copies that sway ([`SceneCompute::sway`](crate::SceneCompute::sway)).
#[derive(Clone, Copy, Debug)]
pub struct Swaying {
    /// Each with its own pose block, in a pose group written by [`GroupWriter::Gpu`].
    ///
    /// [`GroupWriter::Gpu`]: crate::GroupWriter::Gpu
    pub copies: InstanceRange,
    /// The most transforms in a pose block of the copies' models ([`Scenes::pose_block`]).
    ///
    /// [`Scenes::pose_block`]: crate::Scenes::pose_block
    pub parts: u32,
}

/// The ranges of swaying copies that have something to pose, with the running totals of their
/// slots and of the workgroups the sway gives them.
#[derive(Default)]
pub(crate) struct Ranges {
    pub(crate) ranges: Vec<WindRange>,
    pub(crate) slots_end: Vec<u32>,
    pub(crate) groups_end: Vec<u32>,
}

impl Ranges {
    pub(crate) fn of(copies: &[Swaying]) -> Self {
        let mut out = Self::default();
        let (mut slots, mut groups) = (0, 0);
        for s in copies {
            if s.copies.count == 0 || s.parts == 0 {
                continue;
            }
            slots += s.copies.count;
            groups += (u64::from(s.copies.count) * u64::from(s.parts)).div_ceil(64) as u32;
            out.ranges.push(WindRange {
                first: s.copies.first,
                count: s.copies.count,
                parts: s.parts,
                _pad0: 0,
            });
            out.slots_end.push(slots);
            out.groups_end.push(groups);
        }
        out
    }
}

/// A body brushing through foliage: it pushes aside the joints whose shafts it meets, the trunk
/// hardly at all, along a trail of where it was lately, and lets them spring back, swinging a
/// little past rest, as the trail ages. Feed it the body's position each frame ([`Self::update`])
/// and pass it to [`SceneCompute::sway`](crate::SceneCompute::sway).
///
/// The defaults are for a person walking, whose eyes are at the position given.
#[derive(Clone, Debug)]
pub struct Wake {
    /// How hard it pushes; 0 turns it off.
    pub strength: f32,
    /// How far across its reach is, m.
    pub radius: f32,
    /// How far up and down from its center its reach is, m.
    pub half_height: f32,
    /// How far below the given position its center is, m.
    pub center_below: f32,
    /// How long a point of its trail lasts, s.
    pub lifetime: f32,
    /// The springback's swing, Hz.
    pub recovery_frequency: f32,
    /// The springback's decay, per s.
    pub recovery_damping: f32,
    /// How far a joint turns at most, radians.
    pub most_push: f32,
    /// How the push dies toward the trunk: a joint's depth relative to the deepest, to this power.
    pub depth_exponent: f32,
    /// The speed that pushes fully, m/s.
    pub reference_speed: f32,
    /// The push of the body standing still, as a share of the full one.
    pub still_push: f32,
    /// How far the springback swings past rest, as a share of its swing.
    pub overshoot: f32,
    trail: Vec<WakeSample>,
    last: Option<DVec3>,
    previous: DVec3,
    here: Option<WakeSample>,
}

#[derive(Clone, Copy, Debug)]
struct WakeSample {
    position: DVec3,
    direction: Vec3,
    speed: f32,
    age: f32,
}

/// m the body moves between points of its trail.
const WAKE_SPACING: f64 = 0.18;
/// m past which a move is a jump: the trail starts over.
const WAKE_JUMP: f64 = 12.0;

impl Default for Wake {
    fn default() -> Self {
        Self {
            strength: 1.0,
            radius: 1.1,
            half_height: 1.1,
            center_below: 0.9,
            lifetime: 1.4,
            recovery_frequency: 0.8,
            recovery_damping: 2.2,
            most_push: 0.22,
            depth_exponent: 2.5,
            reference_speed: 2.5,
            still_push: 0.4,
            overshoot: 0.25,
            trail: Vec::new(),
            last: None,
            previous: DVec3::ZERO,
            here: None,
        }
    }
}

impl Wake {
    /// Forgets the trail.
    pub fn reset(&mut self) {
        self.trail.clear();
        self.last = None;
        self.here = None;
    }

    /// Moves the body to world position `position` after `delta` s: ages the trail, drops its
    /// expired points and lays a new one each spacing it travels. A jump starts the trail over.
    pub fn update(&mut self, position: DVec3, delta: f32) {
        let dt = if delta > 1e-5 {
            delta.min(0.25)
        } else {
            1.0 / 60.0
        };
        let Some(last) = self.last.filter(|l| position.distance(*l) <= WAKE_JUMP) else {
            self.reset();
            self.last = Some(position);
            self.previous = position;
            return;
        };
        let distance = position.distance(last);
        let step = (position - self.previous).as_vec3();
        let moved = step.length();
        let speed = moved / dt;
        let heading = if moved > 1e-5 {
            step / moved
        } else {
            Vec3::ZERO
        };
        self.previous = position;
        // The body is in the way whether or not it moves.
        self.here = Some(WakeSample {
            position,
            direction: heading,
            speed,
            age: 0.0,
        });
        for s in &mut self.trail {
            s.age += dt;
        }
        let lifetime = self.lifetime;
        self.trail.retain(|s| s.age <= lifetime);
        if distance < WAKE_SPACING {
            return;
        }
        let direction = if moved > 1e-5 {
            heading
        } else {
            ((position - last) / distance).as_vec3()
        };
        if self.trail.len() == WAKE_POINTS as usize {
            self.trail.remove(0);
        }
        self.trail.push(WakeSample {
            position,
            direction,
            speed,
            age: 0.0,
        });
        self.last = Some(position);
    }

    /// The trail for the kernel, relative to `origin`; none where it pushes nothing.
    pub(crate) fn gpu(&self, origin: DVec3) -> Option<WakeGpu> {
        if self.strength <= 0.0 || (self.trail.is_empty() && self.here.is_none()) {
            return None;
        }
        let reference = self.reference_speed.max(0.01);
        let extent = Vec3::new(self.radius, self.half_height, self.radius);
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        let mut points = [WakePoint {
            place: [0.0; 4],
            motion: [0.0; 4],
            age: 0.0,
            half_height: 0.0,
            _pad0: 0.0,
            _pad1: 0.0,
        }; WAKE_POINTS as usize];
        let mut count = 0;
        let mut point = |s: &WakeSample, speed: f32| {
            let center = (s.position - origin).as_vec3() - Vec3::Y * self.center_below;
            lo = lo.min(center - extent);
            hi = hi.max(center + extent);
            points[count] = WakePoint {
                place: center.extend(self.radius).to_array(),
                motion: s.direction.extend(speed).to_array(),
                age: s.age,
                half_height: self.half_height,
                _pad0: 0.0,
                _pad1: 0.0,
            };
            count += 1;
        };
        // The body's own point last, in the newest point's place when the trail is full.
        let kept = self
            .trail
            .len()
            .min(WAKE_POINTS as usize - usize::from(self.here.is_some()));
        for s in &self.trail[..kept] {
            point(s, (s.speed / reference).min(2.0));
        }
        if let Some(s) = &self.here {
            point(s, (s.speed / reference).min(2.0).max(self.still_push));
        }
        Some(WakeGpu {
            lo: lo.extend(self.strength).to_array(),
            hi: hi.extend(0.0).to_array(),
            count: count as u32,
            recovery_frequency: self.recovery_frequency,
            recovery_damping: self.recovery_damping,
            most_push: self.most_push,
            depth_exponent: self.depth_exponent,
            overshoot: self.overshoot,
            _pad0: 0.0,
            _pad1: 0.0,
            points,
        })
    }
}
