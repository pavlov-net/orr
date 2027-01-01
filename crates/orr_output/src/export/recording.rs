//! A film of a view: frames rendered one after another on a clock that steps by the film's frame
//! time, however long each takes, written to a file, and the time each took.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::mpsc::Receiver;
use std::thread::JoinHandle;
use std::time::Instant;

use orr_gpu::{Device, GpuBusy, OutputFormat};
use orr_scene::{FrameStats, FrameTime};

use super::DisplayImage;
use super::video::{Kind, Writer, add_sound, numbered};
use crate::{Display, DisplayRequest, Error, Result};

/// Images between the display and the writer, which take turns with the memory: enough that
/// neither waits for the other over an uneven frame.
const IMAGES: u32 = 4;

/// What to record.
#[derive(Clone, Debug)]
pub struct RecordingDesc {
    /// The file to write: `.mp4`, `.mov` or `.mkv` for a video, or `.png` for images numbered
    /// `NAME-00000.png` and on, which need no `ffmpeg`.
    pub path: PathBuf,
    /// Frames per second of the film, and of the clock it renders by.
    pub rate: u32,
    /// Frames in the film.
    pub frames: u64,
    /// Frames rendered before the film's first and left out of it, for loading, exposure and ray
    /// reconstruction to settle.
    pub settle: u64,
    /// HDR10: PQ in Rec.2020 at 10 bits, in place of SDR.
    pub hdr: bool,
    /// Whether [`Recorded::times`] are also written beside the film, to `NAME.times.csv`.
    pub times_file: bool,
    /// The `ffmpeg` that encodes a video: `ffmpeg` for the one on PATH, or its file.
    pub ffmpeg: PathBuf,
    /// A video's sound: a WAV file, or another that `ffmpeg` reads, which begins with the first
    /// frame rendered, those that settle included. [`Recording::finish`] reads it, so it has to be
    /// whole by then, and need not be there before. Mixes for more speakers than 7.1 become 7.1.
    pub sound: Option<PathBuf>,
}

/// What one frame of a film took to render.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameTimes {
    /// Milliseconds the GPU worked on the frame, passes that ran side by side counted once, without
    /// the copy to the recording.
    pub gpu_ms: f64,
    /// Milliseconds the render thread worked on it ([`FrameStats::cpu_work`]).
    pub cpu_ms: f64,
    /// Milliseconds from its start to the next frame's, waits for the GPU and the encoder included:
    /// how fast the recording went, not how fast the renderer is.
    pub recording_ms: f64,
}

/// Records a [`Display`]'s frames into a file.
///
/// Make it before anything slow, since it checks that the file can be written, then:
///
/// 1. [`Self::open_display`].
/// 2. Until [`Self::done`], render frame after frame into that display, the `i`th at [`Self::time`],
///    and call [`Self::update`] between them. The few after the film's last aren't in it: it waits
///    for the last one's times.
/// 3. [`Self::finish`].
///
/// The file has `partial` in its name until it is whole, so what an interrupted run leaves can't be
/// taken for the film.
///
/// [`RecordingDesc::ffmpeg`], of version 7.1 or newer, encodes a video on the CPU: with x264, or
/// OpenH264 where it was built without that, and with x265 for HDR10. SDR is the display's sRGB
/// signal tagged as BT.709, as screen recorders do. Sound becomes AAC.
pub struct Recording {
    desc: RecordingDesc,
    kind: Kind,
    writer: Option<JoinHandle<Result<(), String>>>,
    busy: GpuBusy,
    /// The id of each frame the display is given, and when it began.
    shown: Option<Receiver<(u64, Instant)>>,
    /// What `shown` has sent, in order.
    frames: Vec<(u64, Instant)>,
    /// Of each frame to render, those that settle included.
    times: Vec<FrameTimes>,
    /// How many of the frames have had their figures.
    completed: usize,
    /// The id of the last frame that had them, of the film or not.
    newest: u64,
}

impl Recording {
    /// Checks that `desc` can be recorded: its folder is there, and for a video an `ffmpeg` with the
    /// encoder.
    pub fn new(desc: RecordingDesc) -> Result<Self> {
        let failed = |problem: String| Error::Recording {
            path: desc.path.clone(),
            problem,
        };
        if desc.rate == 0 || desc.frames == 0 {
            return Err(failed("a film has frames and a rate of at least 1".into()));
        }
        let folder = desc.path.parent().filter(|p| !p.as_os_str().is_empty());
        if let Some(folder) = folder.filter(|f| !f.is_dir()) {
            return Err(failed(format!("there is no folder {}", folder.display())));
        }
        Ok(Self {
            kind: Kind::of(&desc).map_err(failed)?,
            writer: None,
            busy: GpuBusy::default(),
            shown: None,
            frames: Vec::new(),
            times: vec![FrameTimes::default(); (desc.settle + desc.frames) as usize],
            completed: 0,
            newest: 0,
            desc,
        })
    }

    /// The display to render the film into, of `extent` pixels, whose images it writes from a
    /// thread of its own. `frames_in_flight` matches the renderer's. A video's sides are even.
    pub fn open_display(
        &mut self,
        gpu: &Device,
        extent: [u32; 2],
        frames_in_flight: u32,
    ) -> Result<Display> {
        assert!(self.writer.is_none(), "a recording has one display");
        let video = matches!(self.kind, Kind::Video(_));
        if video && extent.iter().any(|n| n % 2 != 0) {
            let [w, h] = extent;
            return Err(self.failed(format!("a video's sides are even, and {w} x {h} isn't")));
        }
        let request = DisplayRequest {
            hdr: self.desc.hdr,
            encoding: self.desc.hdr.then_some(OutputFormat::Hdr10Pq),
            ..DisplayRequest::default()
        };
        let (mut display, images) =
            Display::offscreen(gpu, extent, &request, frames_in_flight, IMAGES)?;
        self.shown = Some(display.watch_frames());
        let (desc, kind) = (self.desc.clone(), self.kind);
        let write = move || {
            orr_gpu::name_thread!("orr recording");
            write_film(&images, &desc, kind)
        };
        let thread = std::thread::Builder::new()
            .name("orr recording".into())
            .spawn(write)
            .map_err(|e| Error::Thread(e.to_string()))?;
        self.writer = Some(thread);
        Ok(display)
    }

    /// Rendered frame `i`'s time from the first one's. It steps by exactly the film's frame time.
    pub fn time(&self, i: u64) -> FrameTime {
        let rate = f64::from(self.desc.rate);
        FrameTime {
            absolute: i as f64 / rate,
            delta: (1.0 / rate) as f32,
        }
    }

    /// Where rendered frame `i` is in the film, in seconds: 0 while it settles.
    pub fn film_seconds(&self, i: u64) -> f64 {
        i.saturating_sub(self.desc.settle) as f64 / f64::from(self.desc.rate)
    }

    /// Takes the figures of the frames that completed since the last call, each frame's once and in
    /// order, as the renderer's `completed_stats` gives them. Fails if the file can't be written any
    /// further.
    pub fn update(&mut self, completed: &[FrameStats]) -> Result<()> {
        let shown = self.shown.iter().flat_map(Receiver::try_iter);
        self.frames.extend(shown);
        for stats in completed {
            self.newest = stats.frame;
            let gpu_ms = self.busy.add(&stats.gpu);
            let n = self.frames.binary_search_by_key(&stats.frame, |f| f.0);
            if let Ok(n) = n
                && let Some(times) = self.times.get_mut(n)
            {
                times.gpu_ms = gpu_ms;
                times.cpu_ms = stats.cpu_work().as_secs_f64() * 1e3;
                self.completed += 1;
            }
        }
        let rendering = self.frames.len() < self.times.len();
        match &self.writer {
            // The film's last image ends it too.
            Some(w) if w.is_finished() && rendering => self.join(),
            _ => Ok(()),
        }
    }

    /// Whether every frame of the film has completed.
    pub fn done(&self) -> bool {
        let count = self.times.len();
        // The last frame takes until the one after it begins.
        self.frames.len() > count && self.newest >= self.frames[count - 1].0
    }

    /// Waits until the film is written, gives it its [`RecordingDesc::sound`], and writes its frames'
    /// times beside it if [`RecordingDesc::times_file`] asks for them. Fails if it isn't
    /// [`Self::done`], or if [`Self::update`] missed a frame's figures.
    pub fn finish(mut self) -> Result<Recorded> {
        if !self.done() {
            return Err(self.failed("its frames haven't all been rendered".into()));
        }
        self.join()?;
        // Told once the times are safe.
        let named = self.name_film();
        let missing = self.times.len() - self.completed;
        if missing > 0 {
            return Err(self.failed(format!(
                "the film is written, but not its times: `update` never had those of {missing} frames"
            )));
        }
        for (times, at) in self.times.iter_mut().zip(self.frames.windows(2)) {
            times.recording_ms = (at[1].1 - at[0].1).as_secs_f64() * 1e3;
        }
        let times = self.times.split_off(self.desc.settle as usize);
        let times_path = (self.desc.times_file).then(|| self.desc.path.with_extension("times.csv"));
        if let Some(to) = &times_path {
            std::fs::write(to, csv(&times, self.desc.rate)).map_err(|e| {
                let to = to.display();
                self.failed(format!(
                    "the film is written, but not its times to {to}: {e}"
                ))
            })?;
        }
        named?;
        Ok(Recorded {
            path: self.desc.path,
            times_path,
            rate: self.desc.rate,
            times,
        })
    }

    /// Gives the film its sound, if it is to have any, and then its name.
    fn name_film(&self) -> Result<()> {
        let RecordingDesc {
            path,
            frames,
            sound,
            ..
        } = &self.desc;
        let partial_path = partial(path);
        match (self.kind, sound) {
            (Kind::Images, _) => (0..*frames)
                .try_for_each(|n| rename(&numbered(&partial_path, n), &numbered(path, n))),
            (Kind::Video(_), None) => rename(&partial_path, path),
            (Kind::Video(_), Some(sound)) => {
                let whole = partial(&partial_path);
                add_sound(&self.desc, &partial_path, sound, &whole)
                    .and_then(|()| rename(&whole, path))
                    .map_err(|e| {
                        let (sound, silent) = (sound.display(), partial_path.display());
                        format!("adding {sound}: {e}; the film without its sound is {silent}")
                    })
                    .map(|()| {
                        // The film is whole without this.
                        let _ = std::fs::remove_file(&partial_path);
                    })
            }
        }
        .map_err(|problem| self.failed(problem))
    }

    fn join(&mut self) -> Result<()> {
        let writer = self.writer.take().expect("a display was opened");
        let written = writer
            .join()
            .unwrap_or_else(|_| Err("its thread panicked".into()));
        written.map_err(|problem| self.failed(problem))
    }

    fn failed(&self, problem: String) -> Error {
        Error::Recording {
            path: self.desc.path.clone(),
            problem,
        }
    }
}

/// A film that was written.
#[derive(Clone, Debug)]
pub struct Recorded {
    /// The file, or what its images' numbers were added to.
    pub path: PathBuf,
    /// The CSV of [`Self::times`], if [`RecordingDesc::times_file`] asked for it.
    pub times_path: Option<PathBuf>,
    /// Its frames per second.
    pub rate: u32,
    /// What each frame took.
    pub times: Vec<FrameTimes>,
}

/// Writes the film `desc` asks for, of `images` from the first frame rendered on, under its
/// [`partial`] name.
fn write_film(
    images: &Receiver<DisplayImage>,
    desc: &RecordingDesc,
    kind: Kind,
) -> Result<(), String> {
    let RecordingDesc { path, frames, .. } = desc;
    let partial = partial(path);
    let mut writer = None;
    let mut written = 0;
    let in_part = |problem, written| {
        format!(
            "{problem} after {written} of {frames} frames; what there is of it is under {}",
            partial.display()
        )
    };
    for image in (images.iter().skip(desc.settle as usize)).take(*frames as usize) {
        let writer = match &mut writer {
            Some(writer) => writer,
            None => writer.insert(match kind {
                Kind::Video(encoder) => Writer::video(desc, encoder, &partial, &image)?,
                Kind::Images => Writer::images(&partial),
            }),
        };
        writer.write(&image).map_err(|e| in_part(e, written))?;
        written += 1;
    }
    let Some(writer) = writer.filter(|_| written == *frames) else {
        return Err(in_part("rendering ended".into(), written));
    };
    writer.finish().map_err(|e| in_part(e, written))
}

fn rename(from: &Path, to: &Path) -> Result<(), String> {
    std::fs::rename(from, to).map_err(|e| format!("naming {}: {e}", to.display()))
}

/// `film.partial.mp4` for `film.mp4`.
fn partial(path: &Path) -> PathBuf {
    let extension = path.extension().unwrap_or_default().to_string_lossy();
    path.with_extension(format!("partial.{extension}"))
}

fn csv(times: &[FrameTimes], rate: u32) -> String {
    let mut out = String::from("frame,film_seconds,gpu_ms,cpu_ms,recording_ms\n");
    for (n, t) in times.iter().enumerate() {
        let at = n as f64 / f64::from(rate);
        let FrameTimes {
            gpu_ms,
            cpu_ms,
            recording_ms,
        } = t;
        writeln!(out, "{n},{at:.6},{gpu_ms:.3},{cpu_ms:.3},{recording_ms:.3}")
            .expect("writing to a string");
    }
    out
}
