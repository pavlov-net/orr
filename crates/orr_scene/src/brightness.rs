//! Which changes of the lamps' brightness put light kept from earlier frames out of date: a lamp
//! that switches, dims or fades does, and a flame that flickers or a lamp too far from every focus
//! to matter doesn't. Distant lights count neither as lamps nor against them: the sky's statistics
//! follow their changes, and nothing here knows a room that they don't reach.

use std::collections::{BTreeMap, BTreeSet};

use orr_math::DVec3;

use crate::{FocusPoint, Light};

/// Seconds over which a light's range and mean of late forget.
const LATE: f32 = 1.0;
/// A light changes where it goes past its range of late, or its mean of late away from the
/// brightness last counted, by more than a share of its brightness and a share of the range's width,
/// so that a flame's own range covers its flicker. The mean finds what fades. So does one that goes
/// darker than DARK of its range of late, unless it was as dark in the LATE seconds before.
const JUMP: f32 = 0.1;
const DRIFT: f32 = 0.2;
const RANGE: f32 = 0.5;
const DARK: f32 = 0.1;
/// A new light may be a flame: until its own range is known, it is taken to range over this share of
/// its first brightness to both sides.
const NEW: f32 = 0.4;
/// The share of the lamps' light at a focus that a lamp gives for its change to put kept light out
/// of date, and that changed lamps give together. A lamp lights what stands around it far more than
/// the focus, so one that gives a hundredth there still lights a good part of the view.
const SHARE_ALONE: f32 = 0.01;
const SHARE_TOGETHER: f32 = 0.1;
/// The share of the light at a focus, the suns' included, past which lamps that change in one frame
/// relight it. A denoiser that starts over shows noise for a few frames, which only a change of most
/// of the picture hides.
const SHARE_RELIT: f32 = 0.5;
/// A lamp nearer to a focus than this many meters counts as so far away, or one that is carried there
/// would outshine those that light the room.
const NEAR: f32 = 3.0;
/// Lux at a focus under which a change is never seen: a starlit night's.
const SEEN: f32 = 0.001;

/// A lamp's brightness, in candela, or for a rect in nits times its area.
struct Level {
    now: f32,
    /// At the last frame.
    last: f32,
    /// At the last change.
    counted: f32,
    low: f32,
    high: f32,
    mean: f32,
    /// Seconds since it was dark.
    lit: f32,
    position: DVec3,
}

/// The lamps' brightness of late.
#[derive(Default)]
pub(crate) struct Brightness {
    levels: BTreeMap<u32, Level>,
    /// The lamps whose brightness of late isn't one value.
    moving: BTreeSet<u32>,
    /// The share of the light at a focus that changed since `changes` last rose, less what is long
    /// ago.
    pending: f32,
    /// The distant lights' illuminance, in lux.
    distant: BTreeMap<u32, f32>,
    /// [`crate::LightTables::brightness_changes`].
    pub(crate) changes: u32,
    /// [`crate::LightTables::relights`].
    pub(crate) relights: u32,
}

impl Level {
    /// Lux that the lamp gives at `focus`, or beside it without one, unshadowed, where its brightness
    /// is `brightness`.
    fn reaches(&self, focus: Option<&FocusPoint>, brightness: f32) -> f32 {
        let squared = focus.map_or(0.0, |f| f.position.distance_squared(self.position) as f32);
        brightness / squared.max(NEAR * NEAR)
    }
}

impl Brightness {
    /// Records what light `id` now is. A light added or removed changes nothing: worlds that stream
    /// do both all the time.
    pub(crate) fn set(&mut self, id: u32, light: Option<&Light>) {
        if let Some(Light::Directional(sun)) = light {
            let lux = orr_color::luminance(sun.illuminance) as f32;
            self.distant.insert(id, lux);
        } else {
            self.distant.remove(&id);
        }
        let lamp = light.and_then(|light| match *light {
            Light::Directional(_) => None,
            Light::Point {
                position,
                intensity,
                ..
            }
            | Light::Sphere {
                position,
                intensity,
                ..
            } => Some((position, orr_color::luminance(intensity) as f32)),
            Light::Rect {
                center,
                edge_x,
                edge_y,
                luminance,
                ..
            } => {
                let area = edge_x.cross(edge_y).length();
                Some((center, orr_color::luminance(luminance) as f32 * area))
            }
        });
        let Some((position, now)) = lamp else {
            self.levels.remove(&id);
            self.moving.remove(&id);
            return;
        };
        let level = self.levels.entry(id).or_insert_with(|| {
            self.moving.insert(id);
            Level {
                now,
                last: now,
                counted: now,
                low: (1.0 - NEW) * now,
                high: (1.0 + NEW) * now,
                mean: now,
                lit: 0.0,
                position,
            }
        });
        level.now = now;
        level.position = position;
        if now != level.last {
            self.moving.insert(id);
        }
    }

    /// Takes in a frame, `delta` seconds after the last, of what the lights are now.
    pub(crate) fn advance(&mut self, foci: &[FocusPoint], delta: f32) {
        let rate = 1.0 - (-delta / LATE).exp();
        self.pending *= 1.0 - rate;
        // The lamps that changed, and by how much.
        let mut changed = Vec::new();
        self.moving.retain(|id| {
            let l = self.levels.get_mut(id).expect("a light it holds");
            l.low += (l.last - l.low) * rate;
            l.high += (l.last - l.high) * rate;
            l.mean += (l.last - l.mean) * rate;
            let flicker = RANGE * (l.high - l.low);
            let past = JUMP * l.now.max(l.high) + flicker;
            let dark = l.now < DARK * l.high;
            let goes_out = dark && l.lit >= LATE;
            let jumped = goes_out || l.now - l.high > past || l.low - l.now > past;
            l.lit = if dark { 0.0 } else { l.lit + delta };
            if jumped {
                // Kept light has followed the mean of late, which the change isn't in yet.
                l.counted = l.mean;
                l.mean = l.now;
            }
            let moved = (l.mean - l.counted).abs();
            if jumped || moved > DRIFT * l.mean.max(l.counted) + flicker {
                changed.push((*id, moved));
                l.counted = l.mean;
            }
            l.low = l.low.min(l.now);
            l.high = l.high.max(l.now);
            l.last = l.now;
            l.high - l.low > 0.01 * l.high
        });
        if changed.is_empty() {
            return;
        }
        // The largest shares at one focus: what lights one view is dark at another.
        let (mut together, mut alone, mut relit) = (0.0f32, 0.0f32, 0.0f32);
        let distant: f32 = self.distant.values().sum();
        let nowhere = foci.is_empty().then_some(None);
        for focus in foci.iter().map(Some).chain(nowhere) {
            let by = |&(ref id, moved): &(u32, f32)| self.levels[id].reaches(focus, moved);
            let sum: f32 = changed.iter().map(by).sum();
            if sum < SEEN {
                continue;
            }
            let all: f32 = (self.levels.values())
                .map(|l| l.reaches(focus, l.now.max(l.high)))
                .sum();
            together = together.max(sum / all);
            relit = relit.max(sum / (all + distant));
            alone = alone.max(changed.iter().map(by).fold(0.0, f32::max) / all);
        }
        self.pending += together;
        if alone > SHARE_ALONE || self.pending > SHARE_TOGETHER {
            self.pending = 0.0;
            self.changes = self.changes.wrapping_add(1);
        }
        if relit > SHARE_RELIT {
            self.relights = self.relights.wrapping_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use orr_math::Vec3;

    use super::*;
    use crate::{DirectionalLight, DiscProfile};

    fn lamp(meters: f64, candela: f32) -> Light {
        Light::Point {
            position: DVec3::X * meters,
            intensity: Vec3::splat(candela),
            shaping: None,
            shadows: true,
        }
    }

    const FRAME: f32 = 1.0 / 60.0;

    /// `changes_of` lamps, where `at` gives every lamp's distance from the focus and brightness.
    fn changes(frames: u32, at: impl Fn(u32) -> Vec<(f64, f32)>) -> Vec<u32> {
        let lamps = |f| {
            at(f)
                .into_iter()
                .map(|(meters, candela)| lamp(meters, candela))
        };
        changes_of(frames, FRAME, |f| lamps(f).collect())
    }

    /// [`changes_seen`] from the origin.
    fn changes_of(frames: u32, delta: f32, at: impl Fn(u32) -> Vec<Light>) -> Vec<u32> {
        changes_seen(&[DVec3::ZERO], frames, delta, at)
    }

    /// The frames of `frames`, `delta` seconds each, whose lights, which `at` gives, count as changed
    /// for views from `eyes`.
    fn changes_seen(
        eyes: &[DVec3],
        frames: u32,
        delta: f32,
        at: impl Fn(u32) -> Vec<Light>,
    ) -> Vec<u32> {
        let mut b = Brightness::default();
        let foci: Vec<_> = eyes.iter().map(|&e| FocusPoint::new(e, 1000.0)).collect();
        (0..frames)
            .filter(|&f| {
                for (id, light) in (0..).zip(at(f)) {
                    b.set(id, Some(&light));
                }
                let before = b.changes;
                b.advance(&foci, delta);
                b.changes != before
            })
            .collect()
    }

    /// The frames of 200 that relight what is around the origin.
    fn relights(at: impl Fn(u32) -> Vec<Light>) -> Vec<u32> {
        let mut b = Brightness::default();
        let foci = [FocusPoint::new(DVec3::ZERO, 1000.0)];
        (0..200)
            .filter(|&f| {
                for (id, light) in (0..).zip(at(f)) {
                    b.set(id, Some(&light));
                }
                let before = b.relights;
                b.advance(&foci, FRAME);
                b.relights != before
            })
            .collect()
    }

    fn sun(lux: f32) -> Light {
        Light::Directional(DirectionalLight {
            direction_to_light: Vec3::Y,
            illuminance: Vec3::splat(lux),
            angular_radius: 0.005,
            disc: DiscProfile::Uniform,
        })
    }

    #[test]
    fn only_lamps_that_give_most_of_the_light_relight_a_place() {
        let steps = |f: u32, low: f32| if f < 100 { 100.0 } else { low };
        let dims = |f| vec![lamp(3.0, steps(f, 25.0)), lamp(-3.0, steps(f, 25.0))];
        assert_eq!(relights(dims), [100]);
        assert_eq!(
            relights(|f| vec![lamp(3.0, 1100.0 - 10.0 * steps(f, 1.0))]),
            [100]
        );
        assert!(relights(|f| vec![lamp(3.0, steps(f, 0.0)), lamp(-3.0, 150.0)]).is_empty());
        assert!(relights(|f| vec![lamp(3.0, steps(f, 0.0)), sun(1000.0)]).is_empty());
        assert_eq!(
            relights(|f| vec![lamp(3.0, steps(f, 0.0)), sun(0.2)]),
            [100]
        );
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
        assert_eq!(found, [200, 400]);
    }

    #[test]
    fn a_flame_that_burns_low_and_high_changes_nothing() {
        for lit in 0..60 {
            let found = changes(3600, |f| vec![(3.0, 100.0 * flame(lit + f))]);
            assert!(found.is_empty(), "lit at {lit}: {found:?}");
        }
    }

    #[test]
    fn a_lamp_that_blinks_soon_changes_nothing() {
        for rate in [30, 60, 120, 240] {
            // On and off for a third of a second each.
            let on = |f: u32| (f / (rate / 3) % 2) as f32;
            let blinks = |f| vec![lamp(3.0, 100.0 * on(f))];
            let found = changes_of(60 * rate, 1.0 / rate as f32, blinks);
            assert!(found.iter().all(|&f| f < 5 * rate), "{rate} Hz: {found:?}");
        }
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
            let back = 0.8 + 0.2 * (f as f32 - 300.0) / 400.0;
            let level = if f < 300 {
                1.0
            } else if f < 700 {
                back
            } else {
                0.8
            };
            vec![(3.0, 100.0 * level)]
        });
        assert!(found.contains(&300) && found.contains(&700), "{found:?}");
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

    #[test]
    fn a_lamp_changes_whatever_the_sun_does_and_the_sun_doesnt() {
        let sunset = |f: u32| 1e5 * (-0.01 * f as f32).exp();
        let found = changes_of(1000, FRAME, |f| {
            let candela = if f < 100 { 100.0 } else { 0.0 };
            vec![sun(sunset(f)), lamp(3.0, candela)]
        });
        assert_eq!(found, [100]);
    }

    #[test]
    fn a_halls_lamp_changes_beside_a_torch_at_the_camera() {
        let hall = |f| if f < 100 { 100.0 } else { 0.0 };
        let found = changes(200, |f| vec![(0.3, 100.0), (11.0, hall(f))]);
        assert_eq!(found, [100]);
    }

    #[test]
    fn a_rooms_only_lamp_changes_beside_another_view_among_floodlights() {
        let far = DVec3::X * 500.0;
        let room = |f| if f < 100 { 100.0 } else { 0.0 };
        let found = changes_seen(&[DVec3::ZERO, far], 200, FRAME, |f| {
            vec![lamp(3.0, room(f)), lamp(505.0, 1e6)]
        });
        assert_eq!(found, [100]);
    }

    #[test]
    fn a_lamp_that_switches_in_a_long_frame_changes() {
        let at = |f| if f < 10 { 100.0 } else { 0.0 };
        assert_eq!(changes_of(20, 5.0, |f| vec![lamp(3.0, at(f))]), [10]);
    }

    #[test]
    fn a_panel_changes_with_the_light_it_gives() {
        let panel = |width: f32, nits: f32| Light::Rect {
            center: DVec3::X,
            edge_x: Vec3::X * width,
            edge_y: Vec3::Y,
            luminance: Vec3::splat(nits),
            shaping: None,
            shadows: true,
        };
        let opens = |f| vec![panel(if f < 100 { 0.1 } else { 1.0 }, 1000.0)];
        assert_eq!(changes_of(200, FRAME, opens), [100]);
        let trades = |f| {
            let width = if f < 100 { 1.0 } else { 0.5 };
            vec![panel(width, 1000.0 / width)]
        };
        assert!(changes_of(200, FRAME, trades).is_empty());
    }
}
