//! The sounds that a scene places, played through FMOD as the scene carries them.

use std::path::Path;
use std::sync::Arc;

use orr::math::Vec3;
use orr::pack::Archive;
use orr::pack::layout::PlacedSound;
use orr::scene::SceneId;
use orr::{Frame, Renderer};
use orr_fmod::fmod::Channel;
use orr_fmod::{Audio, Ears};

use crate::Result;
use crate::play::Clock;
use crate::scene::Scene;
use crate::session::Shot;

/// The most sounds traced at once.
const TRACED: u32 = 64;

pub(crate) struct Sound {
    audio: Audio,
    archive: Arc<Archive>,
    placed: Vec<PlacedSound>,
    playing: Vec<Channel>,
    /// The scene's seeks and speed in the last frame that it moved in, and the round that they
    /// started for.
    was: Option<((u32, f32), Option<f64>)>,
}

impl Sound {
    /// Whether `scene` has any to play.
    pub(crate) fn any(scene: &Scene) -> bool {
        scene.layout.partitions.iter().any(|p| !p.sounds.is_empty())
    }

    /// Plays those of `scene` as its frames come.
    pub(crate) fn live(scene: &Scene, renderer: &mut Renderer) -> Result<Self> {
        Ok(Self::new(Audio::new(renderer, TRACED)?, scene))
    }

    /// Writes them to the WAV file `path`, from the next frame on.
    pub(crate) fn film(path: &Path, scene: &Scene, renderer: &mut Renderer) -> Result<Self> {
        Ok(Self::new(Audio::film(path, renderer, TRACED)?, scene))
    }

    fn new(audio: Audio, scene: &Scene) -> Self {
        let partitions = &scene.layout.partitions;
        Self {
            audio,
            archive: Arc::clone(&scene.archive),
            placed: partitions.iter().flat_map(|p| p.sounds.clone()).collect(),
            playing: Vec::new(),
            was: None,
        }
    }

    /// Plays what sounds in frame `f`, which is `shot` of `stage`.
    pub(crate) fn update(
        &mut self,
        f: &mut Frame<'_>,
        stage: SceneId,
        shot: &Shot<'_>,
        clock: Clock,
    ) -> Result<()> {
        let paused = shot.speed <= 0.0;
        (self.audio.system().get_master_channel_group()?).set_paused(paused)?;
        if !paused {
            let moves = (shot.seeks, shot.speed);
            // They start once a slider holds still.
            let moved = self.was.is_some_and(|(was, _)| was != moves);
            let (round, time) = clock.turn(shot.seconds);
            let now = (moves, (!moved).then_some(round));
            if self.was.replace(now) != Some(now) {
                for channel in self.playing.drain(..) {
                    // One that has ended is none.
                    let _ = channel.stop();
                }
                if !moved {
                    self.start(time, f64::from(shot.speed));
                }
            }
        }
        let turn = shot.eye.rotation();
        let ears = Ears {
            position: shot.eye.position,
            forward: turn * Vec3::NEG_Z,
            up: turn * Vec3::Y,
            ..Ears::default()
        };
        Ok(self.audio.update(f, stage, &ears)?)
    }

    /// Plays them from `time` of the scene on. At another `speed` they start sooner or later, and
    /// keep their pitch.
    fn start(&mut self, time: f64, speed: f64) {
        self.placed.retain(|sound| {
            let placed = PlacedSound {
                start: sound.start / speed,
                stop: sound.stop.map(|stop| stop / speed),
                ..sound.clone()
            };
            let channel = self.audio.place(&self.archive, &placed, time / speed);
            let channel = channel.inspect_err(|e| {
                log::warn!("a sound of the scene is left out: {}: {e}", sound.name);
            });
            self.playing.extend(channel.iter().flatten());
            channel.is_ok()
        });
    }

    /// Call it after each frame.
    pub(crate) fn mix(&mut self, renderer: &mut Renderer) -> Result<()> {
        Ok(self.audio.mix(renderer)?)
    }

    /// Ends them, and a film's file with them.
    pub(crate) fn end(self, renderer: &mut Renderer) {
        self.audio.destroy(renderer);
    }
}
