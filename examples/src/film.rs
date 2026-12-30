//! `--record FILE`: a film of what a window would show, rendered with the real-time shaders on a
//! clock that steps by the film's frame time. The example's [`Window`](crate::window::Window) writes
//! it in place of opening, and logs how long its frames really took.
//!
//! `[--record FILE] [--fps N] [--frames N] [--settle N] [--hdr] [--times] [--ffmpeg FILE]`: the
//! film's `FILE` is an `.mp4`, `.mov` or `.mkv` video, which `--ffmpeg` or the `ffmpeg` on PATH
//! encodes, or a `.png` whose name the numbers of the frames' images are added to. The film has
//! `--fps` frames per second, 60 without it, and `--frames` of them, or as many as its camera's path
//! takes, or else 10 seconds. `--settle` frames render before the first, two seconds of them without
//! it. `--hdr` records HDR10. `--times` writes each frame's times to `FILE` with the extension
//! `.times.csv`. No generated frames are recorded, nor the examples' text over the view.

use std::path::PathBuf;

use orr::Renderer;
use orr::gpu::Device;
use orr::output::{Display, FrameTimes, Recording, RecordingDesc};

use crate::Options;
use crate::fly::Camera;
use crate::path::CameraPath;
use crate::perf::percentile;

/// The film's frames per second without `--fps`.
const RATE: u32 = 60;
/// Seconds that settle before the film without `--settle`.
const SETTLE: u32 = 2;
/// How long a film is, in s, without `--frames` or a path.
const SECONDS: f64 = 10.0;

/// The film `--record` asks for.
#[derive(Clone, Debug)]
pub struct Record {
    /// What to record, [`SECONDS`] long without `--frames`.
    desc: RecordingDesc,
    /// Whether `--frames` says how long the film is.
    counted: bool,
}

impl Record {
    /// The film into `file` that `options` ask for. It panics if the film can't be written, or if
    /// `options` also ask for what a film can't have, before a run does anything slow.
    pub(crate) fn new(options: &Options, file: PathBuf) -> Self {
        let given = |flag| match flag {
            "--headless" => options.headless,
            "--out" => options.out.is_some(),
            _ => options.has(flag),
        };
        for (flag, why) in [
            ("--headless", "it writes a film in place of a still"),
            ("--out", "it writes a film in place of a still"),
            ("--shots", "it writes a film in place of stills"),
            (
                "--reference",
                "a film shows real time; --reference --out renders stills",
            ),
            (
                "--frame-generation",
                "a film renders each of its frames, at any --fps, and shows no generated ones",
            ),
        ] {
            assert!(!given(flag), "--record doesn't go with {flag}: {why}");
        }
        let number = |flag: &str, default: u32| {
            options.value(flag).map_or(default, |n| {
                n.parse()
                    .unwrap_or_else(|_| panic!("{flag} takes a whole number"))
            })
        };
        let rate = number("--fps", RATE);
        let desc = RecordingDesc {
            path: file,
            rate,
            frames: (options.frames).unwrap_or_else(|| frames(SECONDS, rate)),
            settle: number("--settle", SETTLE.saturating_mul(rate)).into(),
            hdr: options.has("--hdr"),
            times_file: options.has("--times"),
            ffmpeg: options.value("--ffmpeg").unwrap_or("ffmpeg").into(),
        };
        CameraPath::from_options(options);
        recording(desc.clone());
        Self {
            desc,
            counted: options.frames.is_some(),
        }
    }

    /// The film's frames per second.
    pub(crate) fn rate(&self) -> u32 {
        self.desc.rate
    }
}

fn recording(desc: RecordingDesc) -> Recording {
    Recording::new(desc).unwrap_or_else(|e| panic!("{e}"))
}

fn frames(seconds: f64, rate: u32) -> u64 {
    (seconds * f64::from(rate)).round() as u64
}

/// The film a [`Window`](crate::window::Window) writes.
pub(crate) struct Film {
    recording: Recording,
    extent: [u32; 2],
    path: Option<CameraPath>,
    settle: u64,
    /// Frames begun, those before the film's first included.
    begun: u64,
}

impl Film {
    /// The film `options` ask for, of `extent` pixels, whose camera goes along `path`.
    pub(crate) fn new(
        options: &Options,
        extent: [u32; 2],
        path: Option<CameraPath>,
    ) -> Option<Self> {
        let record = options.record.as_ref()?;
        let mut desc = record.desc.clone();
        if let (Some(path), false) = (&path, record.counted) {
            desc.frames = frames(path.seconds(), desc.rate);
        }
        Some(Self {
            // A video's sides are even.
            extent: extent.map(|n| n.next_multiple_of(2)),
            path,
            settle: desc.settle,
            begun: 0,
            recording: recording(desc),
        })
    }

    /// The display to render the film into.
    pub(crate) fn open_display(&mut self, gpu: &Device, frames_in_flight: u32) -> Display {
        self.recording
            .open_display(gpu, self.extent, frames_in_flight)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Begins the next frame; false once the film has all of its own.
    pub(crate) fn step(&mut self, renderer: &Renderer) -> bool {
        self.begun += 1;
        self.recording
            .update(renderer.completed_stats())
            .unwrap_or_else(|e| panic!("{e}"));
        !self.recording.done()
    }

    /// Whether this frame is the film's first.
    pub(crate) fn starts(&self) -> bool {
        self.begun == self.settle + 1
    }

    /// Its camera in this frame, if it goes along a path.
    pub(crate) fn camera(&self) -> Option<Camera> {
        let seconds = self.recording.film_seconds(self.begun - 1);
        self.path.as_ref().map(|path| path.at(seconds))
    }

    /// Waits until the film is written, and logs what its frames took.
    pub(crate) fn finish(self) {
        let film = self.recording.finish().unwrap_or_else(|e| panic!("{e}"));
        let of = |time: fn(&FrameTimes) -> f64| film.times.iter().map(time).collect::<Vec<_>>();
        let (gpu, cpu) = (of(|t| t.gpu_ms), of(|t| t.cpu_ms));
        let recording = of(|t| t.recording_ms);
        let budget = 1000.0 / f64::from(film.rate);
        let over = film
            .times
            .iter()
            .filter(|t| t.gpu_ms.max(t.cpu_ms) > budget);
        let times = (film.times_path.as_ref()).map_or_else(String::new, |path| {
            format!(". Each frame's times are in {}", path.display())
        });
        log::info!(
            "wrote {}: {} frames at {} fps. Rendering one took the GPU {:.2} ms and the CPU {:.2} ms \
             in the median, {:.2} and {:.2} ms at the 99th percentile; {} took longer than the \
             {budget:.2} ms the film shows it for. Recording one took {:.2} ms{times}",
            film.path.display(),
            film.times.len(),
            film.rate,
            percentile(&gpu, 0.5),
            percentile(&cpu, 0.5),
            percentile(&gpu, 0.99),
            percentile(&cpu, 0.99),
            over.count(),
            percentile(&recording, 0.5),
        );
    }
}
