//! `--record FILE`: a film of what a window would show, rendered with the real-time shaders on a
//! clock that steps by the film's frame time, with the time each frame really took beside it.
//!
//! `[--record FILE] [--fps N] [--frames N] [--settle N] [--readout] [--hdr] [--ffmpeg FILE]`: the
//! film's `FILE` is an `.mp4`, `.mov` or `.mkv` video, which `--ffmpeg` or the `ffmpeg` on PATH
//! encodes, or a `.png` whose name the numbers of the frames' images are added to. The film has
//! `--fps` frames per second, 60 without it, and `--frames` of them, or as many as the example's
//! camera takes. `--settle` frames render before the first, two seconds of them without it.
//! `--readout` shows the GPU's and the CPU's time per frame over the view, and `--hdr` records
//! HDR10. The times of each frame go to `FILE` with the extension `.times.csv`. No generated frames
//! are recorded.

use orr::gpu::Device;
use orr::output::{Display, DisplayRequest, FrameTimes, Recording, RecordingDesc, UiPass};
use orr::scene::FrameTime;
use orr::{Frame, FrameDesc, Renderer};

use crate::Options;
use crate::overlay::Overlay;
use crate::perf::percentile;
use crate::window::Window;

/// The film's frames per second without `--fps`.
const RATE: u32 = 60;
/// Seconds that settle before the film without `--settle`.
const SETTLE: u32 = 2;
/// The readout's text size, as a share of the film's height.
const READOUT_SIZE: f32 = 0.018;

/// The film `--record` asks for.
pub struct Film {
    recording: Recording,
    /// Whether `--readout` asks for one, drawn by `overlay` once there is a display.
    readout: bool,
    overlay: Option<Overlay>,
    /// Rendered frames begun.
    begun: u64,
}

impl Film {
    /// The film `options` ask for, `seconds` long without `--frames`. Call it before anything slow,
    /// so a film that can't be written fails at once.
    pub fn new(options: &Options, seconds: f64) -> Option<Self> {
        let path = options.record.clone()?;
        for flag in [
            "--headless",
            "--out",
            "--shots",
            "--reference",
            "--frame-generation",
        ] {
            let why = match flag {
                "--frame-generation" => {
                    "a film renders each of its frames, at any --fps, and shows no generated ones"
                }
                "--reference" => "a film shows real time; --reference --out renders stills",
                _ => "--record writes a film in place of a window or a still",
            };
            let given = match flag {
                "--headless" => options.headless,
                "--out" => options.out.is_some(),
                _ => options.has(flag),
            };
            assert!(!given, "--record doesn't go with {flag}: {why}");
        }
        let number = |flag: &str, default: u32| {
            options.value(flag).map_or(default, |n| {
                n.parse()
                    .unwrap_or_else(|_| panic!("{flag} takes a whole number"))
            })
        };
        let rate = number("--fps", RATE);
        let recording = Recording::new(RecordingDesc {
            path,
            rate,
            frames: options
                .frames
                .unwrap_or_else(|| (seconds * f64::from(rate)).round() as u64),
            settle: number("--settle", SETTLE.saturating_mul(rate)).into(),
            hdr: options.has("--hdr"),
            ffmpeg: options.value("--ffmpeg").unwrap_or("ffmpeg").into(),
        })
        .unwrap_or_else(|e| panic!("{e}"));
        Some(Self {
            recording,
            readout: options.has("--readout"),
            overlay: None,
            begun: 0,
        })
    }

    /// The display to render the film into.
    fn open_display(&mut self, gpu: &Device, extent: [u32; 2], frames_in_flight: u32) -> Display {
        self.overlay = self.readout.then(|| Overlay::new(frames_in_flight));
        self.recording
            .open_display(gpu, extent, frames_in_flight)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Frames to render, those before the film's first included.
    pub fn frames(&self) -> u64 {
        self.recording.rendered()
    }

    /// Rendered frame `i`'s time, from the first one's.
    pub fn time(&self, i: u64) -> FrameTime {
        self.recording.time(i)
    }

    /// Where rendered frame `i` is in the film, in seconds: 0 until the film starts.
    pub fn film_seconds(&self, i: u64) -> f64 {
        self.recording.film_seconds(i)
    }

    /// Whether rendered frame `i` is the film's first.
    pub fn starts(&self, i: u64) -> bool {
        i == self.recording.desc().settle
    }

    /// Reads what the frames completed since the last call took.
    fn update(&mut self, renderer: &Renderer) {
        let completed = renderer.completed_stats();
        self.recording
            .update(completed)
            .unwrap_or_else(|e| panic!("{e}"));
    }

    /// Tells it that `frame`, the next to render, has begun.
    fn begin(&mut self, frame: &mut Frame<'_>) {
        self.recording.begin(frame.id());
        let time = self.recording.time(self.begun);
        self.begun += 1;
        let (Some(overlay), Some((_, extent))) = (&mut self.overlay, frame.display()) else {
            return;
        };
        let rate = self.recording.desc().rate;
        let text = readout(self.recording.times(), rate);
        overlay.layout_sized(extent, time, &text, READOUT_SIZE * extent[1] as f32);
    }

    /// Draws the readout into the frame's UI, if `--readout` asks for one.
    pub fn paint(&mut self, pass: &mut UiPass<'_, '_>, frame: u64) {
        if let Some(overlay) = &mut self.overlay {
            overlay.paint(pass, frame);
        }
    }

    /// Waits until the film is written, and logs what its frames took. Every frame of it has
    /// completed.
    pub fn finish(mut self, renderer: &mut Renderer, display: Display) {
        self.update(renderer);
        // It reads the last frames' figures.
        let f = renderer
            .begin_frame(FrameDesc {
                time: FrameTime::default(),
                scenes: &[],
                display: None,
            })
            .expect("begin frame");
        f.end().expect("end frame");
        self.update(renderer);
        let film = self
            .recording
            .finish(display)
            .unwrap_or_else(|e| panic!("{e}"));
        let of = |time: fn(&FrameTimes) -> f64| film.times.iter().map(time).collect::<Vec<_>>();
        let (gpu, cpu) = (of(|t| t.gpu_ms), of(|t| t.cpu_ms));
        let recording = of(|t| t.recording_ms);
        let budget = 1000.0 / f64::from(film.rate);
        let over = film
            .times
            .iter()
            .filter(|t| t.gpu_ms.max(t.cpu_ms) > budget);
        log::info!(
            "wrote {}: {} frames at {} fps. Rendering one took the GPU {:.2} ms and the CPU {:.2} ms \
             in the median, {:.2} and {:.2} ms at the 99th percentile; {} took longer than the \
             {budget:.2} ms the film shows it for. Recording one took {:.2} ms. Each frame's times are in {}",
            film.path.display(),
            film.times.len(),
            film.rate,
            percentile(&gpu, 0.5),
            percentile(&cpu, 0.5),
            percentile(&gpu, 0.99),
            percentile(&cpu, 0.99),
            over.count(),
            percentile(&recording, 0.5),
            film.times_path.display()
        );
    }
}

/// The display a run renders into: `window`'s, asked for with `request`, or `film`'s of `extent`
/// pixels. A headless run has none.
pub fn open_display(
    window: Option<&Window>,
    film: Option<&mut Film>,
    gpu: &Device,
    request: &DisplayRequest,
    extent: [u32; 2],
    frames_in_flight: u32,
) -> Option<Display> {
    match (window, film) {
        (Some(w), _) => Some(w.open_display(gpu, request, frames_in_flight)),
        (None, Some(film)) => Some(film.open_display(gpu, extent, frames_in_flight)),
        (None, None) => None,
    }
}

/// Begins a frame, of `film` if there is one.
pub fn begin_frame<'a>(
    mut film: Option<&mut Film>,
    renderer: &'a mut Renderer,
    desc: FrameDesc<'a>,
) -> Frame<'a> {
    if let Some(film) = film.as_deref_mut() {
        film.update(renderer);
    }
    let mut frame = renderer.begin_frame(desc).expect("begin frame");
    if let Some(film) = film {
        film.begin(&mut frame);
    }
    frame
}

/// What the readout says: the mean and the longest over the last half second of `times`, and that
/// the film's own pace is no measure of them.
fn readout(times: &[FrameTimes], rate: u32) -> String {
    let half = &times[times.len().saturating_sub(rate.div_ceil(2) as usize)..];
    let mean = |time: fn(&FrameTimes) -> f64| {
        half.iter().map(time).sum::<f64>() / half.len().max(1) as f64
    };
    let longest = half.iter().map(|t| t.gpu_ms).fold(0.0, f64::max);
    format!(
        "GPU {:.1} ms (longest {longest:.1})  CPU {:.1} ms\nrendered offline, shown at {rate} fps",
        mean(|t| t.gpu_ms),
        mean(|t| t.cpu_ms),
    )
}
