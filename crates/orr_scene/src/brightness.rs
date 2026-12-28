//! Which changes of the lights' brightness put light kept from earlier frames out of date: a lamp
//! that switches, dims or fades does, and a flame that flickers or a lamp too far from every focus
//! to matter doesn't.

use std::collections::{BTreeMap, BTreeSet};

use orr_math::DVec3;

use crate::{FocusPoint, Light};

/// Frames over which a light's range and mean of late forget.
const LATE: f32 = 60.0;
/// A light changes where it goes past its range of late, or its mean of late away from the
/// brightness last counted, by more than a share of its brightness and a share of the range's width,
/// so that a flame's own range covers its flicker. The mean finds what fades. So does one that goes
/// darker than DARK of its range of late, unless it was as dark in the LATE frames before.
const JUMP: f32 = 0.1;
const DRIFT: f32 = 0.2;
const RANGE: f32 = 0.5;
const DARK: f32 = 0.1;
/// The share of the light at the foci that a light gives for its change to put kept light out of
/// date, and that changed lights give together. A lamp lights what stands around it far more than
/// the focus, so one that gives a hundredth there still lights a good part of the view.
const SHARE_ALONE: f32 = 0.01;
const SHARE_TOGETHER: f32 = 0.1;

struct Level {
    now: f32,
    /// At the last frame.
    last: f32,
    /// At the last change.
    counted: f32,
    low: f32,
    high: f32,
    mean: f32,
    /// Frames since it was dark.
    lit: f32,
    /// Where it stands, and how large it is, in square meters; none for a distant light.
    place: Option<(DVec3, f32)>,
}

/// The lights' brightness of late.
#[derive(Default)]
pub(crate) struct Brightness {
    levels: BTreeMap<u32, Level>,
    /// The lights whose brightness of late isn't one value.
    moving: BTreeSet<u32>,
    /// The share of the light at the foci that changed since `changes` last rose, less what is long
    /// ago.
    pending: f32,
    /// [`crate::LightTables::brightness_changes`].
    pub(crate) changes: u32,
}

impl Level {
    /// Lux that the light gives at the focus it is nearest to, for its body unshadowed, where its
    /// brightness is `brightness`. Within a meter it counts as a meter away.
    fn reaches(&self, foci: &[FocusPoint], brightness: f32) -> f32 {
        let Some((at, size)) = self.place else {
            return brightness;
        };
        let nearest = foci
            .iter()
            .map(|f| f.position.distance_squared(at) as f32)
            .fold(f32::INFINITY, f32::min);
        let squared = if foci.is_empty() { 1.0 } else { nearest };
        brightness * size / squared.max(1.0)
    }
}

impl Brightness {
    /// Records what light `id` now is. A light added or removed changes nothing: worlds that stream
    /// do both all the time.
    pub(crate) fn set(&mut self, id: u32, light: Option<&Light>) {
        let Some(light) = light else {
            self.levels.remove(&id);
            self.moving.remove(&id);
            return;
        };
        let (color, place) = match *light {
            Light::Directional(d) => (d.illuminance, None),
            Light::Point {
                position,
                intensity,
                ..
            }
            | Light::Sphere {
                position,
                intensity,
                ..
            } => (intensity, Some((position, 1.0))),
            Light::Rect {
                center,
                edge_x,
                edge_y,
                luminance,
                ..
            } => (luminance, Some((center, edge_x.cross(edge_y).length()))),
        };
        let now = orr_color::luminance(color) as f32;
        let level = self.levels.entry(id).or_insert(Level {
            now,
            last: now,
            counted: now,
            low: now,
            high: now,
            mean: now,
            lit: 0.0,
            place,
        });
        level.now = now;
        level.place = place;
        if now != level.last {
            self.moving.insert(id);
        }
    }

    /// Takes in a frame of what the lights are now.
    pub(crate) fn advance(&mut self, foci: &[FocusPoint]) {
        let rate = 1.0 - (-1.0 / LATE).exp();
        self.pending *= 1.0 - rate;
        let (mut changed, mut most) = (0.0, 0.0f32);
        self.moving.retain(|id| {
            let l = self.levels.get_mut(id).expect("a light it holds");
            l.low += (l.last - l.low) * rate;
            l.high += (l.last - l.high) * rate;
            l.mean += (l.now - l.mean) * rate;
            let flicker = RANGE * (l.high - l.low);
            let past = JUMP * l.now.max(l.high) + flicker;
            let dark = l.now < DARK * l.high;
            let goes_out = dark && l.lit >= LATE;
            let jumped = goes_out || l.now - l.high > past || l.low - l.now > past;
            l.lit = if dark { 0.0 } else { l.lit + 1.0 };
            if jumped {
                // Kept light has followed the mean of late.
                l.counted = l.mean;
                l.mean = l.now;
            }
            let moved = (l.mean - l.counted).abs();
            if jumped || moved > DRIFT * l.mean.max(l.counted) + flicker {
                let by = l.reaches(foci, moved);
                changed += by;
                most = most.max(by);
                l.counted = l.mean;
            }
            l.low = l.low.min(l.now);
            l.high = l.high.max(l.now);
            l.last = l.now;
            l.high - l.low > 0.01 * l.high
        });
        if changed == 0.0 {
            return;
        }
        let all: f32 = (self.levels.values())
            .map(|l| l.reaches(foci, l.now.max(l.high)))
            .sum();
        self.pending += changed / all.max(f32::MIN_POSITIVE);
        if most > SHARE_ALONE * all || self.pending > SHARE_TOGETHER {
            self.pending = 0.0;
            self.changes = self.changes.wrapping_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use orr_math::Vec3;

    use super::*;

    fn lamp(meters: f64, candela: f32) -> Light {
        Light::Point {
            position: DVec3::X * meters,
            intensity: Vec3::splat(candela),
            shaping: None,
            shadows: true,
        }
    }

    /// The frames of `frames` whose lights count as changed, where `at` gives every light's distance
    /// from the focus and brightness.
    fn changes(frames: u32, at: impl Fn(u32) -> Vec<(f64, f32)>) -> Vec<u32> {
        let mut b = Brightness::default();
        let foci = [FocusPoint::new(DVec3::ZERO, 1000.0)];
        (0..frames)
            .filter(|&f| {
                for (id, (meters, candela)) in (0..).zip(at(f)) {
                    b.set(id, Some(&lamp(meters, candela)));
                }
                let before = b.changes;
                b.advance(&foci);
                b.changes != before
            })
            .collect()
    }

    /// Between 0.5 and 1, as uneven as a fire.
    fn flame(frame: u32) -> f32 {
        let t = frame as f32 / 60.0;
        0.75 + 0.1 * (19.0 * t).sin() + 0.08 * (31.0 * t).sin() + 0.07 * (47.0 * t).sin()
    }

    #[test]
    fn a_lamp_that_switches_changes_at_once_beside_a_flame() {
        let lit = |f| !(200..400).contains(&f);
        let found = changes(600, |f| {
            vec![
                (3.0, 100.0 * flame(f)),
                (4.0, if lit(f) { 100.0 } else { 0.0 }),
            ]
        });
        assert!(found.contains(&200) && found.contains(&400), "{found:?}");
        // The flame's range takes a second or so to know.
        let flickers = found.iter().filter(|&&f| f > 60 && f != 200 && f != 400);
        assert_eq!(flickers.count(), 0, "{found:?}");
    }

    #[test]
    fn a_flame_that_burns_low_and_high_changes_nothing() {
        let found = changes(3600, |f| vec![(3.0, 100.0 * (2.0 * flame(f) - 0.9))]);
        assert!(found.iter().all(|&f| f < 60), "{found:?}");
    }

    #[test]
    fn a_lamp_that_blinks_soon_changes_nothing() {
        let found = changes(3600, |f| vec![(3.0, 100.0 * (f / 20 % 2) as f32)]);
        assert!(found.iter().all(|&f| f < 300), "{found:?}");
    }

    #[test]
    fn a_flame_that_goes_out_changes_at_once() {
        for at in 200..230 {
            let found = changes(300, |f| {
                let wild = 100.0 * (2.0 * flame(f) - 0.9);
                vec![(3.0, if f < at { wild } else { 0.0 }), (3.0, 100.0)]
            });
            assert!(found.contains(&at), "out at {at}: {found:?}");
        }
    }

    #[test]
    fn a_lamp_that_crept_back_and_drops_again_changes() {
        let found = changes(1000, |f| {
            let back = 0.8 + 0.2 * (f as f32 - 100.0) / 400.0;
            let level = if f < 100 {
                1.0
            } else if f < 500 {
                back
            } else {
                0.8
            };
            vec![(3.0, 100.0 * level)]
        });
        assert!(found.contains(&100) && found.contains(&500), "{found:?}");
    }

    #[test]
    fn a_slow_fade_changes() {
        let found = changes(400, |f| {
            vec![(3.0, 100.0 - 0.25 * (f.clamp(20, 320) - 20) as f32)]
        });
        assert!(found.len() >= 3 && found[0] < 200, "{found:?}");
    }

    #[test]
    fn far_lamps_change_only_together() {
        let near = (2.0, 100.0);
        let one = |f| if f < 50 { 100.0 } else { 0.0 };
        assert_eq!(changes(100, |f| vec![near, (15.0, one(f))]), [50]);
        let alone = changes(100, |f| vec![near, (60.0, one(f))]);
        assert!(alone.is_empty(), "{alone:?}");
        let all = changes(100, |f| {
            let far = std::iter::repeat_n((60.0, one(f)), 200);
            std::iter::once(near).chain(far).collect()
        });
        assert_eq!(all, [50]);
    }
}
