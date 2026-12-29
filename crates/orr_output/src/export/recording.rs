//! A film of a view: frames rendered one after another on a clock that steps by the film's frame
//! time, however long each takes, written to a file with the time each took beside it.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::mpsc::Receiver;
use std::thread::JoinHandle;
use std::time::Instant;

use orr_gpu::{Device, GpuBusy, OutputFormat};
use orr_scene::{FrameStats, FrameTime};

use super::DisplayImage;
use super::video::{Kind, Writer, numbered};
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
    /// The `ffmpeg` that encodes a video: `ffmpeg` for the one on PATH, or its file.
    pub ffmpeg: PathBuf,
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
/// 1. [`Self::open_display`], and render each frame into that display.
/// 2. For each of [`Self::rendered`] frames, call [`Self::update`], begin the frame at
///    [`Self::time`], and tell [`Self::begin`] its id.
/// 3. After the last, [`Self::update`], wait until it completes, begin and end an empty frame, which
///    reads the figures of those before it, [`Self::update`] again and [`Self::finish`].
///
/// The file has `partial` in its name until it is whole, so what an interrupted run leaves can't be
/// taken for the film.
///
/// [`RecordingDesc::ffmpeg`], of version 7.1 or newer, encodes a video on the CPU: with x264, or
/// OpenH264 where it was built without that, and with x265 for HDR10. SDR is the display's sRGB
/// signal tagged as BT.709, as screen recorders do.
pub struct Recording {
    desc: RecordingDesc,
    kind: Kind,
    writer: Option<JoinHandle<Result<(), String>>>,
    busy: GpuBusy,
    /// The id of the first frame rendered.
    first: Option<u64>,
    /// Of each frame begun, those that settle included.
    times: Vec<FrameTimes>,
    /// How many of the frames have completed, so that their times are whole.
    completed: usize,
    /// When the last frame began.
    last: Option<Instant>,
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
            first: None,
            times: Vec::new(),
            completed: 0,
            last: None,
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
        let (display, images) =
            Display::offscreen(gpu, extent, &request, frames_in_flight, IMAGES)?;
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

    /// What it records.
    pub fn desc(&self) -> &RecordingDesc {
        &self.desc
    }

    /// Frames to render: those that settle and the film's.
    pub fn rendered(&self) -> u64 {
        self.desc.settle + self.desc.frames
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

    /// Tells it that the next frame to render has begun, with orr's frame id `id`. Ids of a
    /// recording's frames follow one another.
    pub fn begin(&mut self, id: u64) {
        self.lap();
        self.first.get_or_insert(id);
        self.times.push(FrameTimes::default());
    }

    /// Ends the time of the frame begun last.
    fn lap(&mut self) {
        let now = Instant::now();
        if let (Some(last), Some(times)) = (self.last.replace(now), self.times.last_mut()) {
            times.recording_ms = (now - last).as_secs_f64() * 1e3;
        }
    }

    /// Takes the figures of the frames that completed since the last call, each frame's once and in
    /// order, as the renderer's `completed_stats` gives them. Fails if the file can't be written any
    /// further.
    pub fn update(&mut self, completed: &[FrameStats]) -> Result<()> {
        for stats in completed {
            let gpu_ms = self.busy.add(&stats.gpu);
            let n = self.first.and_then(|first| stats.frame.checked_sub(first));
            if let Some(times) = n.and_then(|n| self.times.get_mut(n as usize)) {
                times.gpu_ms = gpu_ms;
                times.cpu_ms = stats.cpu_work().as_secs_f64() * 1e3;
                self.completed += 1;
            }
        }
        match &self.writer {
            // The film's last image ends it too.
            Some(w) if w.is_finished() && (self.times.len() as u64) < self.rendered() => {
                self.join()
            }
            _ => Ok(()),
        }
    }

    /// Times of the frames completed so far, those that settle included, oldest first: for a readout
    /// over the film.
    pub fn times(&self) -> &[FrameTimes] {
        &self.times[..self.completed]
    }

    /// Waits until the film is written, and writes its frames' times beside it, to `NAME.times.csv`.
    /// `display` is the one [`Self::open_display`] made.
    pub fn finish(mut self, display: Display) -> Result<Recorded> {
        self.lap();
        // Ends its present thread, once that has sent every image, and with it the writer.
        drop(display);
        self.join()?;
        let missing = self.times.len() - self.completed;
        if missing > 0 {
            return Err(self.failed(format!(
                "the film is written, but not its times: `update` never had those of {missing} frames"
            )));
        }
        let times = self.times.split_off(self.desc.settle as usize);
        let times_path = self.desc.path.with_extension("times.csv");
        std::fs::write(&times_path, csv(&times, self.desc.rate))
            .map_err(|e| self.failed(format!("writing {}: {e}", times_path.display())))?;
        Ok(Recorded {
            path: self.desc.path,
            times_path,
            rate: self.desc.rate,
            times,
        })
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
    /// The CSV of [`Self::times`].
    pub times_path: PathBuf,
    /// Its frames per second.
    pub rate: u32,
    /// What each frame took.
    pub times: Vec<FrameTimes>,
}

/// Writes the film `desc` asks for, of `images` from the first frame rendered on. The file takes its
/// name when it is whole.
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
    writer.finish().map_err(|e| in_part(e, written))?;
    let named = |from: &Path, to: &Path| {
        std::fs::rename(from, to).map_err(|e| format!("naming {}: {e}", to.display()))
    };
    match kind {
        Kind::Video(_) => named(&partial, path),
        Kind::Images => {
            (0..*frames).try_for_each(|n| named(&numbered(&partial, n), &numbered(path, n)))
        }
    }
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
