//! `orr render`: renders a scene while it plays, into a film or images.

use std::collections::VecDeque;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use orr::lighting::LightingDebugView;
use orr::output::{Display, Recording, RecordingDesc, ScreenshotRequest};
use orr_examples::path::CameraPath;
use serde_json::json;

use crate::args::{Level, Render};
use crate::look::{Picture, REFERENCE_SETTLE};
use crate::scene::Scene;
use crate::session::{Session, Shot, gpu};
use crate::sound::Sound;
use crate::{Result, print_json};

/// Seconds of film of a scene that nothing says the length of.
const SECONDS: f64 = 10.0;
/// Seconds that `--orbit` takes when `--duration` doesn't say.
const ORBIT_SECONDS: f64 = 18.0;
/// Frames until what a view needs is loading.
const LOADING: u32 = 8;
/// Samples in each frame of the reference.
const SAMPLES: u32 = 1024;
/// The most images written at once.
const WRITERS: usize = 4;
/// How often the log says how far a render is.
const REPORT_EVERY: Duration = Duration::from_secs(10);

/// What `--out` asks for.
#[derive(Clone, Debug, PartialEq)]
enum Out {
    Film,
    Image,
    /// What goes before and after each image's number, and the digits that it has at least.
    Images {
        before: String,
        digits: usize,
        after: String,
    },
}

impl Out {
    fn of(path: &Path) -> Result<Self> {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let extension = path.extension().unwrap_or_default().to_string_lossy();
        let image = match extension.to_ascii_lowercase().as_str() {
            "png" | "exr" => true,
            "mp4" | "mov" | "mkv" => false,
            _ => {
                let path = path.display();
                return Err(
                    format!("{path}: orr writes .mp4, .mov, .mkv, .png and .exr files").into(),
                );
            }
        };
        let Some((before, after)) = name.split_once('#') else {
            return Ok(if image { Self::Image } else { Self::Film });
        };
        let rest = after.trim_start_matches('#');
        if !image || rest.contains('#') {
            return Err("only images have numbers, and one each, such as shot.####.png".into());
        }
        Ok(Self::Images {
            before: before.into(),
            digits: 1 + after.len() - rest.len(),
            after: rest.into(),
        })
    }

    /// The file of frame `n`.
    fn file(&self, path: &Path, n: u64) -> PathBuf {
        match self {
            Self::Film | Self::Image => path.to_owned(),
            Self::Images {
                before,
                digits,
                after,
            } => path.with_file_name(format!("{before}{n:0digits$}{after}")),
        }
    }
}

/// Part `k` of `n` of `frames`, whose sizes differ by 1 at most.
fn chunk(frames: &Range<u64>, [k, n]: [u64; 2]) -> Range<u64> {
    let count = frames.end - frames.start;
    let edge = |k: u64| frames.start + (u128::from(count) * u128::from(k) / u128::from(n)) as u64;
    edge(k - 1)..edge(k)
}

/// The runs of frames in a row that `wanted` holds for.
fn runs(frames: Range<u64>, wanted: impl Fn(u64) -> bool) -> Vec<Range<u64>> {
    let mut runs: Vec<Range<u64>> = Vec::new();
    for n in frames.filter(|&n| wanted(n)) {
        match runs.last_mut() {
            Some(run) if run.end == n => run.end = n + 1,
            _ => runs.push(n..n + 1),
        }
    }
    runs
}

/// The first of the frames that play unseen before frame `n`: `settle` of them, but one at least,
/// which `n` moves on from, and none before `next`.
fn lead_in(n: u64, settle: u32, next: u64) -> u64 {
    n.saturating_sub(settle.max(1).into()).max(next)
}

fn check(args: &Render, out: &Out) -> Result<()> {
    let only = |given: bool, holds: bool, problem: &str| match given && !holds {
        true => Err(problem.to_owned()),
        false => Ok(()),
    };
    let film = *out == Out::Film;
    let numbered = matches!(out, Out::Images { .. });
    let reference = args.look.quality.quality == Level::Reference;
    only(args.hdr, film, "--hdr is for films")?;
    only(
        film && args.look.size.is_some(),
        args.look
            .size
            .is_none_or(|sides| sides.iter().all(|n| n % 2 == 0)),
        "a film's width and height are even",
    )?;
    only(
        args.resume,
        !film,
        "a film can't go on where it stopped; render numbered images, such as shot.####.png",
    )?;
    only(
        args.chunk.is_some(),
        numbered,
        "--chunk is for numbered images, such as shot.####.png",
    )?;
    only(
        args.time > 0.0,
        *out == Out::Image,
        "--time is for a single image; --frames picks the frames of a film",
    )?;
    only(
        args.duration.is_some() || args.frames.is_some(),
        *out != Out::Image,
        "--duration and --frames are for films and numbered images",
    )?;
    only(
        args.samples.is_some() || args.time_limit.is_some(),
        reference,
        "--samples and --time-limit are for --quality reference",
    )?;
    let folder = args.out.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(folder) = folder.filter(|f| !f.is_dir()) {
        return Err(format!("there is no folder {}", folder.display()).into());
    }
    Ok(())
}

pub(crate) fn render(args: &Render) -> Result<()> {
    // Everything that can be wrong with the options, before the cook, which can take long.
    let out = Out::of(&args.out)?;
    check(args, &out)?;
    args.look.quality.check()?;
    gpu()?;
    let film = |frames, sound| {
        Recording::new(RecordingDesc {
            path: args.out.clone(),
            rate: args.fps,
            frames,
            // Rendered elsewhere, as are the samples of the reference.
            settle: 0,
            hdr: args.hdr,
            times_file: false,
            ffmpeg: args.ffmpeg.clone(),
            sound,
        })
    };
    if out == Out::Film {
        film(1, None)?;
    }
    let path = args.path.as_deref().map(CameraPath::read).transpose()?;

    let motion = &args.look.motion;
    let scene = Scene::open(&args.source, motion.clip.as_deref())?;
    let framing = args.orbit || path.is_some();
    let picture = Picture::new(&scene, &args.look, args.pass, framing)?;
    let path = path.or_else(|| {
        let eye = &picture.eye;
        let seconds = args.duration.filter(|s| *s > 0.0).unwrap_or(ORBIT_SECONDS);
        (args.orbit).then(|| CameraPath::orbit(picture.center, eye.position, eye.fov_y, seconds))
    });
    let frames = match (&out, args.frames) {
        (Out::Image, _) => 0..1,
        (_, Some([first, last])) => first..last + 1,
        _ => {
            let animation = Some(scene.seconds / f64::from(motion.speed)).filter(|s| *s > 0.0);
            let along = path.as_ref().map(CameraPath::seconds);
            let seconds = args.duration.or(along).or(animation).unwrap_or(SECONDS);
            0..(seconds * f64::from(args.fps)).round().max(1.0) as u64
        }
    };
    let frames = match args.chunk {
        Some(part) => chunk(&frames, part),
        None => frames,
    };
    let missing = |n| !(args.resume && out.file(&args.out, n).exists());
    let runs = runs(frames, missing);
    let count: u64 = runs.iter().map(|r| r.end - r.start).sum();
    let started = Instant::now();
    if count == 0 {
        log::info!("every image is there already");
    } else {
        let sound = (out == Out::Film && Sound::any(&scene))
            .then(|| Scratch(args.out.with_extension("partial.wav")));
        let sound = sound.as_ref().map(|s| s.0.as_path());
        let job = Job {
            args,
            sound,
            out: &out,
            picture: &picture,
            path: path.as_ref(),
            runs: &runs,
        };
        let recording = match out {
            Out::Film => Some(film(count, sound.map(Path::to_owned))?),
            _ => None,
        };
        job.run(&scene, recording)?;
    }
    let files: Vec<PathBuf> = match out {
        Out::Film => vec![args.out.clone()],
        _ => (runs.into_iter().flatten())
            .map(|n| out.file(&args.out, n))
            .collect(),
    };
    let seconds = started.elapsed().as_secs_f64();
    if args.json {
        let files: Vec<_> = files.iter().map(|f| f.to_string_lossy()).collect();
        return print_json(&json!({"files": files, "frames": count, "seconds": seconds}));
    }
    if let [first, rest @ ..] = files.as_slice() {
        let more = match rest.last() {
            Some(last) => format!(" to {}", last.display()),
            None => String::new(),
        };
        log::info!("wrote {}{more} in {seconds:.0} s", first.display());
    }
    Ok(())
}

/// A file that is no longer needed when this goes.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        // It may never have been written.
        let _ = std::fs::remove_file(&self.0);
    }
}

struct Job<'a> {
    args: &'a Render,
    /// Where the sound of a film goes until it is in it.
    sound: Option<&'a Path>,
    out: &'a Out,
    picture: &'a Picture,
    path: Option<&'a CameraPath>,
    /// The frames to render, one at least.
    runs: &'a [Range<u64>],
}

impl Job<'_> {
    fn run(&self, scene: &Scene, recording: Option<Recording>) -> Result<()> {
        let mut session = Session::new(scene, &self.args.look, self.picture, false)?;
        if !session.denoises && self.picture.lighting.reference.is_none() {
            log::info!("the frames aren't denoised");
        }
        let mut sink = match recording {
            Some(mut film) => {
                let size = self.picture.size;
                let display = film.open_display(session.gpu, size, session.frames_in_flight)?;
                Sink::Film(film.into(), display.into())
            }
            None => Sink::Images {
                pending: VecDeque::new(),
                writers: VecDeque::new(),
            },
        };
        let rendered = self.frames(scene, &mut session, &mut sink);
        if rendered.is_err() && matches!(sink, Sink::Film(..)) {
            // Its display goes before the session.
            session.wait()?;
            return rendered;
        }
        // No earlier than the last sample, or the bodies would start over.
        let last = self.runs[self.runs.len() - 1].end - 1;
        // The images that are done are whole even if a later one isn't.
        let finished = sink.finish(session, || self.shot(last + 1, 0.0, 1.0 / 60.0));
        rendered.and(finished)
    }

    /// Renders the frames into `sink`.
    fn frames(&self, scene: &Scene, session: &mut Session, sink: &mut Sink) -> Result<()> {
        let reference = self.picture.lighting.reference.is_some();
        let settle = self.args.settle.unwrap_or(match () {
            () if reference => REFERENCE_SETTLE,
            () if self.args.look.quality.quality == Level::Draft => 15,
            () => 60,
        });
        let samples = match reference {
            true => self.args.samples.unwrap_or(SAMPLES),
            false => 1,
        };
        // Those of a film's frame are spread over the time that the shutter is open. A still holds.
        let traced = matches!(
            self.picture.lighting.debug_view,
            LightingDebugView::Traced(_)
        );
        let open = match reference && !traced && *self.out != Out::Image {
            true => f64::from(self.args.look.lens.shutter) / f64::from(samples),
            false => 0.0,
        };
        let limit = (self.args.time_limit).map_or(Duration::MAX, Duration::from_secs_f64);
        let mut progress = Progress::new(self.runs.iter().map(|r| r.end - r.start).sum());
        let step = 1.0 / self.args.fps as f32;
        let mut next = None;
        for run in self.runs {
            for n in run.clone() {
                if n == run.start {
                    // The scene moves up to frame `n`, as in a render that starts sooner: what the
                    // denoiser has of the frames before it moved too.
                    let first = lead_in(n, settle, next.unwrap_or(0));
                    if next != Some(first) {
                        // What it shows at its end loads first.
                        let end = n.saturating_sub(1);
                        let before = [
                            (end, LOADING),
                            (first, settle.saturating_sub((n - first) as u32)),
                        ];
                        for (at, frames) in &before[usize::from(first == end)..] {
                            let held = |i| Shot {
                                cut: i == 0,
                                ..self.shot(*at, 0.0, 1.0 / 60.0)
                            };
                            session.settle(*frames, held, |session| sink.update(session))?;
                        }
                    }
                    for unseen in first..n {
                        session.frame(None, self.shot(unseen, 0.0, step))?;
                        sink.update(session)?;
                    }
                    next = Some(run.end);
                    progress.go_on();
                }
                if let Some(path) = self.sound.filter(|_| session.sound.is_none()) {
                    session.sound = Some(Sound::film(path, scene, &mut session.renderer)?);
                }
                session.mean.restart(0);
                let began = Instant::now();
                for i in 0..samples {
                    let ends = i + 1 == samples || began.elapsed() >= limit;
                    // The last one lasts as long as those that are left out.
                    let lasts = if ends { samples - i } else { 1 };
                    let delta = step * lasts as f32 / samples as f32;
                    let shot = self.shot(n, open * f64::from(i), delta);
                    if ends {
                        sink.take(session, shot, self.out.file(&self.args.out, n))?;
                        break;
                    }
                    session.frame(None, shot)?;
                    sink.update(session)?;
                }
                progress.done();
            }
        }
        Ok(())
    }

    /// Frame `n`, `share` of the way to the next one.
    fn shot(&self, n: u64, share: f64, delta: f32) -> Shot<'_> {
        let seconds = match self.out {
            Out::Image => self.args.time,
            _ => (n as f64 + share) / f64::from(self.args.fps),
        };
        let mut shot = Shot::of(
            self.picture,
            seconds * f64::from(self.args.look.motion.speed),
            delta,
        );
        shot.speed = self.args.look.motion.speed;
        if let Some(path) = self.path {
            shot.eye = path.at(seconds);
        }
        shot
    }
}

/// Says now and then how far a render is.
struct Progress {
    count: u64,
    finished: u64,
    /// What the finished frames took.
    spent: Duration,
    /// When the last of them ended, or what no one sees before the next.
    went_on: Instant,
    reported: Instant,
}

impl Progress {
    fn new(count: u64) -> Self {
        let now = Instant::now();
        Self {
            count,
            finished: 0,
            spent: Duration::ZERO,
            went_on: now,
            reported: now,
        }
    }

    /// Leaves out the time since the last frame.
    fn go_on(&mut self) {
        self.went_on = Instant::now();
    }

    fn done(&mut self) {
        self.finished += 1;
        self.spent += self.went_on.elapsed();
        self.go_on();
        if self.finished == self.count || self.reported.elapsed() < REPORT_EVERY {
            return;
        }
        self.reported = Instant::now();
        let each = self.spent.as_secs_f64() / self.finished as f64;
        let left = each * (self.count - self.finished) as f64;
        let left = match left {
            s if s < 90.0 => format!("{s:.0} s"),
            s if s < 90.0 * 60.0 => format!("{:.0} min", s / 60.0),
            s => format!("{:.1} h", s / 3600.0),
        };
        let (finished, count) = (self.finished, self.count);
        log::info!("{finished} of {count} frames, about {left} left");
    }
}

/// Where the frames go.
enum Sink {
    Film(Box<Recording>, Box<Display>),
    Images {
        /// The images whose frames haven't completed, by their ids.
        pending: VecDeque<(u64, PathBuf)>,
        /// Each writes a file.
        writers: VecDeque<JoinHandle<Result<(), String>>>,
    },
}

impl Sink {
    /// Renders `shot` as the film's next frame, or as the image `file`.
    fn take(&mut self, session: &mut Session, mut shot: Shot<'_>, file: PathBuf) -> Result<()> {
        match self {
            Self::Film(_, display) => {
                session.frame(Some(display), shot)?;
            }
            Self::Images { pending, .. } => {
                let extension = file.extension().unwrap_or_default();
                shot.screenshot = Some(match extension.eq_ignore_ascii_case("exr") {
                    true => ScreenshotRequest::SceneReferred {
                        rec709: matches!(shot.lighting.debug_view, LightingDebugView::Traced(_)),
                    },
                    false => ScreenshotRequest::Display { include_ui: false },
                });
                pending.push_back((session.frame(None, shot)?, file));
            }
        }
        self.update(session)
    }

    /// Takes what the GPU has finished. Call it after every frame.
    fn update(&mut self, session: &mut Session) -> Result<()> {
        match self {
            Self::Film(film, _) => Ok(film.update(session.renderer.completed_stats())?),
            Self::Images { pending, writers } => {
                save(session, pending, writers, session.completed())
            }
        }
    }

    /// Writes what is left. `after` is a frame after the last.
    fn finish<'a>(self, mut session: Session, after: impl Fn() -> Shot<'a>) -> Result<()> {
        match self {
            Self::Film(mut film, mut display) => {
                if let Some(sound) = session.sound.take() {
                    sound.end(&mut session.renderer);
                }
                while !film.done() {
                    session.frame(Some(&mut display), after())?;
                    film.update(session.renderer.completed_stats())?;
                }
                display.wait_idle();
                session.wait()?;
                drop(display);
                film.finish()?;
            }
            Self::Images {
                mut pending,
                mut writers,
            } => {
                session.wait()?;
                save(&mut session, &mut pending, &mut writers, u64::MAX)?;
                writers.into_iter().try_for_each(written)?;
                if let Some((_, file)) = pending.front() {
                    return Err(format!("{} never arrived", file.display()).into());
                }
            }
        }
        Ok(())
    }
}

/// Has `writers` write the images of frames at or before `completed`.
fn save(
    session: &mut Session,
    pending: &mut VecDeque<(u64, PathBuf)>,
    writers: &mut VecDeque<JoinHandle<Result<(), String>>>,
    completed: u64,
) -> Result<()> {
    if pending.is_empty() {
        return Ok(());
    }
    for image in session.renderer.screenshots(session.history, completed) {
        let Some((_, file)) = pending.pop_front_if(|(id, _)| *id == image.frame) else {
            return Err("an image arrived out of order".into());
        };
        if writers.len() == WRITERS
            && let Some(first) = writers.pop_front()
        {
            written(first)?;
        }
        writers.push_back(std::thread::spawn(move || {
            // Each file takes its name when it is whole.
            let extension = file.extension().unwrap_or_default().to_string_lossy();
            let partial = file.with_extension(format!("partial.{extension}"));
            (image.save(&partial))
                .and_then(|()| std::fs::rename(&partial, &file))
                .map_err(|e| format!("{}: {e}", file.display()))
        }));
    }
    Ok(())
}

/// Waits for a file.
fn written(writer: JoinHandle<Result<(), String>>) -> Result<()> {
    let result = writer.join();
    Ok(result.map_err(|_| "the thread that writes an image panicked")??)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbered_images_take_the_digits_of_their_name() {
        let path = Path::new("out/shot.###.exr");
        let out = Out::of(path).unwrap();
        assert_eq!(out.file(path, 7), Path::new("out/shot.007.exr"));
        assert_eq!(out.file(path, 1234), Path::new("out/shot.1234.exr"));
        assert_eq!(Out::of(Path::new("a.PNG")).unwrap(), Out::Image);
        assert_eq!(Out::of(Path::new("a.mp4")).unwrap(), Out::Film);
        for bad in ["a.#.mp4", "a.#.#.png", "a.gif", "a"] {
            assert!(Out::of(Path::new(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn chunks_cover_every_frame_once() {
        let frames = 5..28;
        let parts: Vec<_> = (1..=10).map(|k| chunk(&frames, [k, 10])).collect();
        assert_eq!(parts.iter().cloned().flatten().collect::<Vec<_>>(), {
            frames.collect::<Vec<_>>()
        });
        assert!(parts.iter().all(|p| (2..=3).contains(&(p.end - p.start))));
    }

    #[test]
    fn a_run_plays_in_from_the_one_before_it() {
        assert_eq!(lead_in(0, 60, 0), 0);
        assert_eq!(lead_in(40, 60, 0), 0);
        assert_eq!(lead_in(100, 60, 0), 40);
        // Frame 100 has one to move on from.
        assert_eq!(lead_in(100, 0, 0), 99);
        // Without a cut where the last run ended.
        assert_eq!(lead_in(100, 60, 98), 98);
        assert_eq!(lead_in(100, 60, 12), 40);
    }

    #[test]
    fn a_resumed_render_takes_the_gaps() {
        let there = [2, 3, 6];
        let gaps = runs(0..8, |n| !there.contains(&n));
        assert_eq!(gaps, [0..2, 4..6, 7..8]);
        assert!(runs(2..4, |n| !there.contains(&n)).is_empty());
    }
}
