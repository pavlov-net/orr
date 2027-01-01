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
/// Seconds that the scene's time is off by where it has jumped.
const JUMP: f64 = 0.1;

pub(crate) struct Sound {
    audio: Audio,
    archive: Arc<Archive>,
    placed: Vec<PlacedSound>,
    playing: Vec<Channel>,
    /// The scene's time and speed in the last frame that it moved in.
    was: Option<(f64, f32)>,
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
            let time = clock.turn(shot.seconds);
            let speed = f64::from(shot.speed);
            let on = self.was.is_some_and(|(was, before)| {
                let moved = speed * f64::from(shot.delta);
                before == shot.speed && (time - was - moved).abs() < JUMP * speed.max(1.0)
            });
            self.was = Some((time, shot.speed));
            if !on {
                self.start(time, speed)?;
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
    fn start(&mut self, time: f64, speed: f64) -> Result<()> {
        for channel in self.playing.drain(..) {
            // One that has ended is none.
            let _ = channel.stop();
        }
        for sound in &self.placed {
            let sound = PlacedSound {
                start: sound.start / speed,
                stop: sound.stop.map(|stop| stop / speed),
                ..sound.clone()
            };
            let channel = self.audio.place(&self.archive, &sound, time / speed)?;
            self.playing.extend(channel);
        }
        Ok(())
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
