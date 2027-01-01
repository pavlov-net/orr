//! Writing a recording's images: raw frames piped to an `ffmpeg` process, or numbered PNGs.

use std::ffi::OsStr;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};

use orr_gpu::OutputFormat;

use super::{DisplayImage, RecordingDesc};
use crate::ResolvedDisplay;

/// An encoder's name for `ffmpeg`, then the arguments that keep its quality near where compression
/// stops showing.
type Encoder = &'static [&'static str];

/// The encoders of SDR video, best first. They run on the CPU, since one on the GPU would compete
/// with the frames being timed.
const SDR: &[Encoder] = &[
    &["libx264", "-crf", "16"],
    // What builds without GPL code have. It has no constant rate factor, and makes one keyframe
    // unless told how often.
    &[
        "libopenh264",
        "-g",
        "250",
        "-profile:v",
        "high",
        "-qmin",
        "20",
        "-qmax",
        "20",
    ],
];
const HDR: &[Encoder] = &[&["libx265", "-crf", "16"]];
/// The encoder of sound, and the speakers it encodes for that players know. Others are mixed to the
/// nearest of them.
const SOUND: Encoder = &["aac", "-b:a", "320k"];
const SPEAKERS: &str = "aformat=channel_layouts=mono|stereo|5.1|7.1";

/// For players that start before they have the whole file.
const FAST_START: &[&str] = &["-movflags", "+faststart"];

/// The kinds of file a recording's extension names.
#[derive(Clone, Copy, Debug)]
pub(super) enum Kind {
    Video(Encoder),
    /// Numbered PNGs.
    Images,
}

impl Kind {
    /// The kind of file `desc` asks for. For a video, checks that its `ffmpeg` runs and can encode
    /// it.
    pub(super) fn of(desc: &RecordingDesc) -> Result<Self, String> {
        let extension = desc.path.extension().and_then(OsStr::to_str);
        match extension.map(str::to_ascii_lowercase).as_deref() {
            Some("mp4" | "mov" | "mkv") => encoder(desc).map(Self::Video),
            Some("png") if desc.sound.is_some() => Err("numbered images hold no sound".into()),
            Some("png") => Ok(Self::Images),
            _ => Err("a recording is an .mp4, .mov, .mkv or .png file".into()),
        }
    }
}

/// The best encoder that `desc`'s `ffmpeg` has for its images. Fails if that has none for its sound.
fn encoder(desc: &RecordingDesc) -> Result<Encoder, String> {
    let ffmpeg = &desc.ffmpeg;
    let listed = Command::new(ffmpeg)
        .args(["-hide_banner", "-encoders"])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| match e.kind() {
            io::ErrorKind::NotFound => format!(
                "a video needs ffmpeg, and there is no {}; install it, say where it is, or record \
                 numbered images to a .png path",
                ffmpeg.display()
            ),
            _ => format!("running {}: {e}", ffmpeg.display()),
        })?;
    let listed = String::from_utf8_lossy(&listed.stdout);
    let best = |encoders: &[Encoder]| {
        let found = (encoders.iter()).find(|e| listed.split_whitespace().any(|word| word == e[0]));
        found.copied().ok_or_else(|| {
            let names: Vec<&str> = encoders.iter().map(|e| e[0]).collect();
            format!(
                "{} was built without {}, which the video needs",
                ffmpeg.display(),
                names.join(" or ")
            )
        })
    };
    if desc.sound.is_some() {
        best(&[SOUND])?;
    }
    best(if desc.hdr { HDR } else { SDR })
}

/// Where the images go, in order.
pub(super) enum Writer {
    Video { ffmpeg: Child, frames: ChildStdin },
    Images { path: PathBuf, written: u64 },
}

impl Writer {
    /// Starts an `ffmpeg` that encodes the film `desc` asks for, of images like `image`, into
    /// `path`.
    pub(super) fn video(
        desc: &RecordingDesc,
        encoder: Encoder,
        path: &Path,
        image: &DisplayImage,
    ) -> Result<Self, String> {
        // A second pass over the whole file, which one that is to have sound goes through anyway.
        let fast = if desc.sound.is_none() {
            FAST_START
        } else {
            &[]
        };
        let mut ffmpeg = encode(desc)
            .args(arguments(encoder, image.size, desc.rate, &image.display))
            .args(fast)
            .arg(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()
            .map_err(|e| format!("starting {}: {e}", desc.ffmpeg.display()))?;
        let frames = ffmpeg.stdin.take().expect("piped");
        Ok(Self::Video { ffmpeg, frames })
    }

    /// Writes PNGs numbered from 0 beside `path`: `film-00000.png` for `film.png`.
    pub(super) fn images(path: &Path) -> Self {
        Self::Images {
            path: path.to_owned(),
            written: 0,
        }
    }

    pub(super) fn write(&mut self, image: &DisplayImage) -> Result<(), String> {
        match self {
            Self::Video { ffmpeg, frames } => {
                frames.write_all(image.signal()).map_err(|e| {
                    // It closes its end only when it stops, which it has said why.
                    match ffmpeg.wait() {
                        Ok(status) => format!("ffmpeg stopped early ({status})"),
                        Err(_) => format!("writing to ffmpeg: {e}"),
                    }
                })
            }
            Self::Images { path, written } => {
                let path = numbered(path, *written);
                *written += 1;
                let saved = match image.display.encoding {
                    OutputFormat::Sdr => {
                        // The GPU idles while an image is written, and lowers its clock.
                        image.srgb8().save_png_with(&path, png::Compression::Fast)
                    }
                    _ => image.screenshot().save(&path),
                };
                saved.map_err(|e| format!("writing {}: {e}", path.display()))
            }
        }
    }

    /// Ends the file and waits until it is whole.
    pub(super) fn finish(self) -> Result<(), String> {
        let Self::Video { mut ffmpeg, frames } = self else {
            return Ok(());
        };
        drop(frames);
        ended(ffmpeg.wait())
    }
}

/// An `ffmpeg` that writes a file and says only what goes wrong.
fn encode(desc: &RecordingDesc) -> Command {
    let mut ffmpeg = Command::new(&desc.ffmpeg);
    ffmpeg.args(["-hide_banner", "-loglevel", "error", "-y"]);
    ffmpeg
}

fn ended(status: io::Result<ExitStatus>) -> Result<(), String> {
    match status {
        Ok(status) if status.success() => Ok(()),
        Ok(status) => Err(format!("ffmpeg failed ({status})")),
        Err(e) => Err(format!("waiting for ffmpeg: {e}")),
    }
}

/// Writes the film `desc` asks for to `to`, of the images in the video `silent` and its part of
/// `sound`.
pub(super) fn add_sound(
    desc: &RecordingDesc,
    silent: &Path,
    sound: &Path,
    to: &Path,
) -> Result<(), String> {
    let seconds = |frames: u64| (frames as f64 / f64::from(desc.rate)).to_string();
    let status = encode(desc)
        .arg("-i")
        .arg(silent)
        .args(["-ss", &seconds(desc.settle), "-t", &seconds(desc.frames)])
        .arg("-i")
        .arg(sound)
        .args(["-map", "0:v", "-map", "1:a", "-c:v", "copy"])
        .args(["-af", SPEAKERS, "-c:a"])
        .args(SOUND)
        // Or sound that ends before the film begins would leave it silent without a word.
        .args(["-abort_on", "empty_output_stream"])
        .args(FAST_START)
        .arg(to)
        .stdin(Stdio::null())
        .status();
    ended(status)
}

/// `film-00012.png` for `film.png` and 12.
pub(super) fn numbered(path: &Path, n: u64) -> PathBuf {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    path.with_file_name(format!("{stem}-{n:05}.png"))
}

/// `ffmpeg`'s arguments between the general ones and the output.
fn arguments(
    encoder: Encoder,
    [w, h]: [u32; 2],
    rate: u32,
    display: &ResolvedDisplay,
) -> Vec<String> {
    let hdr = display.encoding == OutputFormat::Hdr10Pq;
    // (input texels, output texels, matrix, primaries, transfer)
    let (from, to, matrix, primaries, transfer) = if hdr {
        (
            "x2bgr10le",
            "yuv420p10le",
            "bt2020nc",
            "bt2020",
            "smpte2084",
        )
    } else {
        ("bgr0", "yuv420p", "bt709", "bt709", "bt709")
    };
    let scaled = if hdr { "bt2020" } else { matrix };
    let filter = format!(
        "scale=out_color_matrix={scaled}:out_range=tv:flags=bicubic+accurate_rnd+full_chroma_int,\
         format={to},\
         setparams=range=tv:color_primaries={primaries}:color_trc={transfer}:colorspace={matrix}"
    );
    let mut out: Vec<String> = [
        "-f",
        "rawvideo",
        "-pixel_format",
        from,
        "-video_size",
        &format!("{w}x{h}"),
        "-framerate",
        &rate.to_string(),
        "-i",
        "pipe:0",
        "-vf",
        &filter,
        "-c:v",
    ]
    .map(String::from)
    .into();
    out.extend(encoder.iter().map(|&s| s.into()));
    out.extend(
        [
            "-color_range",
            "tv",
            "-color_primaries",
            primaries,
            "-color_trc",
            transfer,
            "-colorspace",
            matrix,
        ]
        .map(String::from),
    );
    if let Some(m) = display.hdr_metadata() {
        // Chromaticities in 1/50,000 and luminances in 1/10,000 cd/m².
        let xy = |[x, y]: [f32; 2]| {
            let [x, y] = [x, y].map(|c| (f64::from(c) * 50_000.0).round());
            format!("({x},{y})")
        };
        let [r, g, b] = m.primaries.map(xy);
        let [most, least] =
            [m.max_luminance, m.min_luminance].map(|l| (f64::from(l) * 10_000.0).round());
        out.extend([
            "-x265-params".into(),
            format!(
                "log-level=error:hdr10=1:repeat-headers=1:\
                 master-display=G{g}B{b}R{r}WP{}L({most},{least}):max-cll={},{}",
                xy(m.white),
                m.max_cll.round(),
                m.max_fall.round()
            ),
            // The tag Apple's players want HEVC under.
            "-tag:v".into(),
            "hvc1".into(),
        ]);
    }
    out
}
