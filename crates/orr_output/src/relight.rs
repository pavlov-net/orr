//! When much of the light in a view changes from one frame to the next, as where a room's lamps
//! switch: a denoiser that keeps its history would show the old light for tens of frames.

use crate::MID_GRAY;
use crate::shaders::relight::{TILES_X, TILES_Y, TileLight};

/// The share of the light shown past which a change relights the view. A denoiser that starts over
/// shows noise for a few frames, which only a change of much of the picture hides.
const SHARE: f32 = 0.35;
/// Frames over which [`Relight::usual`] follows a view.
const USUAL_FRAMES: f32 = 8.0;
/// Exposed luminance at which samples are cut: well past where they show no brighter.
const SHOWN: f32 = 16.0;

/// What a view's frames measured of their light before they were denoised.
pub(crate) struct Relight {
    /// The newest frame's that has completed.
    last: Option<Box<TileLight>>,
    /// The share of the light that changed from frame to frame of late: noise, things that move, lamps
    /// that flicker.
    usual: f32,
    /// The luminance the newest recorded frame cuts its samples at.
    cut: f32,
    /// The newest frame that shows another place than the one before.
    began: u64,
    /// The newest frame on which the denoiser's history started over.
    restarted: u64,
    /// The view was relit since then.
    pub(crate) due: bool,
}

impl Default for Relight {
    fn default() -> Self {
        Self {
            last: None,
            usual: 0.0,
            cut: f32::MAX,
            began: 0,
            restarted: 0,
            due: false,
        }
    }
}

impl Relight {
    /// Takes in the light of `frame`, the next that was measured.
    pub(crate) fn take(&mut self, frame: u64, light: &TileLight) {
        let last = self.last.replace(Box::new(*light));
        let Some(last) = last.filter(|_| frame > self.began) else {
            self.usual = 0.0;
            return;
        };
        let share = changed(&last, light);
        let unusual = share - self.usual > SHARE * (1.0 - self.usual);
        if let Some(path) = std::env::var_os("ORR_REC_TILES") {
            use std::io::Write as _;
            let mut file = std::fs::File::options()
                .create(true)
                .append(true)
                .open(path)
                .expect("tiles");
            writeln!(
                file,
                "{{\"frame\":{frame},\"began\":{},\"restarted\":{},\"share\":{share:e},\"usual\":{:e},\"unusual\":{unusual},\"cut\":{:e},\"exposure\":{:e},\"luminance\":{:?},\"as_before\":{:?},\"motion\":{:?}}}",
                self.began, self.restarted, self.usual, self.cut, light.exposure, light.luminance, light.as_before, light.motion,
            ).expect("tiles");
        }
        self.usual += (share - self.usual) / USUAL_FRAMES;
        self.due |= unusual && frame > self.restarted;
    }

    /// Records that `frame` shows another place than the one before.
    pub(crate) fn begin(&mut self, frame: u64) {
        self.began = frame;
    }

    /// Records that the denoiser's history started over on `frame`.
    pub(crate) fn restarted(&mut self, frame: u64) {
        self.restarted = frame;
        self.due = false;
    }

    /// The luminances to cut the last frame's samples at and the next's.
    pub(crate) fn cuts(&mut self) -> [f32; 2] {
        let next = (self.last.as_ref()).map_or(f32::MAX, |last| SHOWN / last.exposure);
        [std::mem::replace(&mut self.cut, next), next]
    }
}

/// The share of the light shown that came or went between two frames, at the places both show. A tile
/// counts by how bright it shows, so neither a dark sky nor one bright window outweighs the rest.
fn changed(before: &TileLight, after: &TileLight) -> f32 {
    let (mut shared, mut all, mut moved) = (0, 0.0, 0.0);
    for (i, (&now, motion)) in after.as_before.iter().zip(&after.motion).enumerate() {
        let (x, y) = (i as u32 % TILES_X, i as u32 / TILES_X);
        let at = [
            x as f32 + motion[0] * TILES_X as f32,
            y as f32 + motion[1] * TILES_Y as f32,
        ];
        let Some(then) = light_at(before, at) else {
            continue;
        };
        shared += 1;
        let (low, high) = (now.min(then), now.max(then));
        if high > 0.0 {
            let shown = high * after.exposure;
            let weight = shown / (shown + MID_GRAY);
            all += weight;
            moved += weight * (1.0 - low / high);
        }
    }
    // The few places a wide turn leaves in the frame say little of the light.
    let enough = shared >= after.motion.len() / 2 && all > 0.0;
    if enough { moved / all } else { 0.0 }
}

/// The light at `at`, in tiles from the first one's center, or none outside the frame.
fn light_at(light: &TileLight, at: [f32; 2]) -> Option<f32> {
    let top = [(TILES_X - 1) as f32, (TILES_Y - 1) as f32];
    if (0..2).any(|k| !(-0.5..=top[k] + 0.5).contains(&at[k])) {
        return None;
    }
    let [x, y] = [at[0].clamp(0.0, top[0]), at[1].clamp(0.0, top[1])];
    let tile = |x: f32, y: f32| light.luminance[y as usize * TILES_X as usize + x as usize];
    let row = |y| {
        let next = tile((x + 1.0).min(top[0]), y);
        tile(x, y) + (next - tile(x, y)) * x.fract()
    };
    let next = row((y + 1.0).min(top[1]));
    Some(row(y) + (next - row(y)) * y.fract())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(luminance: impl Fn(usize) -> f32) -> TileLight {
        let luminance = std::array::from_fn(luminance);
        TileLight {
            exposure: 0.01,
            luminance,
            as_before: luminance,
            motion: [[0.0; 2]; _],
        }
    }

    /// Whether each of `frames`, from frame 1 on, relit the view.
    fn relit(frames: &[TileLight]) -> Vec<bool> {
        let mut r = Relight::default();
        let take = |(f, light): (u64, &TileLight)| {
            r.take(f, light);
            std::mem::take(&mut r.due)
        };
        (1..).zip(frames).map(take).collect()
    }

    #[test]
    fn a_view_is_relit_where_much_of_its_light_changes_at_once() {
        // Lamps over a town under a black sky, which go down and come back.
        let town = |lamps: f32| frame(|i| if i < 72 { 0.0 } else { lamps });
        let [low, high] = [town(6.0), town(20.0)];
        assert_eq!(
            relit(&[high, low, low, high, high]),
            [false, true, false, true, false]
        );
        // A lamp over a third of the view, beside light that stays.
        let part = |lamp: f32| frame(|i| if i % 3 == 0 { lamp } else { 20.0 });
        assert_eq!(relit(&[part(20.0), part(0.0), part(20.0)]), [false; 3]);
        // The same change over many frames.
        let fade: Vec<_> = (0..60).map(|i| town(20.0 * 0.9f32.powi(i))).collect();
        assert_eq!(relit(&fade), [false; 60]);
    }

    #[test]
    fn a_view_whose_tiles_are_all_noise_stops_being_relit() {
        // Each tile's light is as good as random from frame to frame, as in a room lit through a gap.
        let random = |i: usize, f: usize| ((i + 1) * (f + 7) * 7919 % 997) as f32 / 997.0;
        let noise = |f| frame(|i| 100.0 * random(i, f).powi(4));
        let frames: Vec<_> = (0..100).map(noise).collect();
        assert!(changed(&frames[50], &frames[51]) > SHARE);
        assert_eq!(relit(&frames)[16..], [false; 84]);
    }

    #[test]
    fn a_camera_that_turns_relights_nothing() {
        // Columns of light and dark, which each frame shows three and a half tiles further left.
        let columns = |turn: f32| {
            let light = |i: usize| 10.0 + 9.0 * (0.8 * ((i % 16) as f32 + turn)).sin();
            TileLight {
                motion: [[3.5 / 16.0, 0.0]; _],
                ..frame(light)
            }
        };
        let turned: Vec<_> = (0..20).map(|f| columns(3.5 * f as f32)).collect();
        let still = |f: &TileLight| TileLight {
            motion: [[0.0; 2]; _],
            ..*f
        };
        assert!(changed(&turned[0], &still(&turned[1])) > SHARE);
        assert_eq!(relit(&turned), [false; 20]);
    }

    #[test]
    fn a_history_that_started_over_since_has_the_new_light() {
        let mut r = Relight::default();
        r.take(1, &frame(|_| 20.0));
        r.restarted(3);
        r.take(2, &frame(|_| 20.0));
        r.take(3, &frame(|_| 2.0));
        assert!(!r.due);
        r.take(4, &frame(|_| 20.0));
        assert!(r.due);
        // Another place, darker than the one before.
        r.restarted(5);
        r.begin(5);
        r.take(5, &frame(|_| 2.0));
        assert!(!r.due);
        r.take(6, &frame(|_| 20.0));
        assert!(r.due);
    }
}
