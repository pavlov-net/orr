//! What the command line takes.

use std::convert::Infallible;
use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use orr::lighting::{MAX_BOUNCES, MAX_PHOTONS};
use orr::output::Reconstruction;
use orr_atmosphere::HeightFog;
use orr_cook::{Quality as CookQuality, Subdivision, VariantSelection};
use orr_examples::fly::Camera;

/// The one on PATH.
const FFMPEG: &str = "ffmpeg";

/// Renders, plays and cooks USD, glTF and cooked orr scenes.
#[derive(Parser)]
#[command(name = "orr", version)]
pub(crate) struct Cli {
    /// Say nothing but warnings and errors
    #[arg(short, long, global = true)]
    pub(crate) quiet: bool,
    #[command(subcommand)]
    pub(crate) command: Command,
}

#[derive(Subcommand)]
pub(crate) enum Command {
    /// Render a scene to a film or images, without a window
    Render(Render),
    /// Play a scene in a window
    #[command(
        after_help = "WASD, Q and E move, shift moves faster, the right mouse button looks around, \
                            space pauses, L logs the view as --view takes it and H hides the panel."
    )]
    View(View),
    /// List what a scene holds
    Info(Info),
    /// Cook a scene, or what a manifest lists, into an .orr file
    Cook(Cook),
    /// Check an .orr file for damage
    Verify(Verify),
    /// Say what one pixel of a scene shows and why
    Probe(Probe),
    /// Measure how different two images look
    Compare(Compare),
    /// Time a scene's frames and the passes in them
    Bench(Bench),
    /// Check what this machine can run
    Doctor(Doctor),
}

/// Which scene.
#[derive(Args)]
pub(crate) struct Source {
    /// A .usd, .usda, .usdc, .usdz, .gltf, .glb or .orr file
    #[arg(value_name = "SCENE", required_unless_present = "scene", value_parser = file)]
    pub(crate) file: Option<PathBuf>,
    /// The same as SCENE
    #[arg(long, value_name = "FILE", conflicts_with = "file", value_parser = file)]
    pub(crate) scene: Option<PathBuf>,
    /// The scene to take from an .orr file that holds several
    #[arg(long, value_name = "NAME", hide_short_help = true)]
    pub(crate) asset: Option<String>,
    #[command(flatten)]
    pub(crate) usd: Usd,
    /// Fail if the scene has anything that orr leaves out
    #[arg(long, hide_short_help = true)]
    pub(crate) strict: bool,
}

impl Source {
    pub(crate) fn path(&self) -> &PathBuf {
        let given = self.file.as_ref().or(self.scene.as_ref());
        given.expect("clap requires one of them")
    }
}

/// How a USD stage is read.
#[derive(Args, Default)]
pub(crate) struct Usd {
    /// Select a variant of a USD stage; can be given more than once
    #[arg(long = "variant", value_name = "PRIM:SET=NAME", value_parser = parse_variant, hide_short_help = true)]
    pub(crate) variants: Vec<VariantSelection>,
    /// What a USD stage's subdivision surfaces become [default: cage, or refined where a cage can't
    /// follow what moves it]
    #[arg(long, value_name = "HOW", hide_short_help = true)]
    pub(crate) subdivision: Option<Surface>,
    /// The time code at which a USD stage's values that don't play are read [default: its start]
    #[arg(
        long,
        value_name = "CODE",
        allow_hyphen_values = true,
        hide_short_help = true
    )]
    pub(crate) stage_time: Option<f64>,
}

impl Usd {
    pub(crate) fn given(&self) -> bool {
        !self.variants.is_empty() || self.subdivision.is_some() || self.stage_time.is_some()
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum Surface {
    /// Smooth, cut into triangles each frame as finely as the view needs
    Cage,
    /// Smooth, as a mesh with levels of detail
    Refined,
    /// The control faces
    Hull,
}

impl From<Surface> for Subdivision {
    fn from(surface: Surface) -> Self {
        match surface {
            Surface::Cage => Self::Cage,
            Surface::Refined => Self::Refined,
            Surface::Hull => Self::Hull,
        }
    }
}

/// How a scene plays and what is seen of it.
#[derive(Args)]
pub(crate) struct Look {
    /// The size of the image in pixels [default: 1920 wide, and as tall as the camera's shape makes it]
    #[arg(long, value_name = "WxH", value_parser = orr_examples::parse_extent)]
    pub(crate) size: Option<[u32; 2]>,
    #[command(flatten)]
    pub(crate) lens: Lens,
    #[command(flatten)]
    pub(crate) light: Light,
    #[command(flatten)]
    pub(crate) motion: Motion,
    #[command(flatten)]
    pub(crate) quality: Quality,
}

#[derive(Args)]
#[command(next_help_heading = "Camera")]
pub(crate) struct Lens {
    /// The camera to look through, by its name or the end of its path [default: the first, or one
    /// that frames the scene]
    #[arg(long, value_name = "NAME")]
    pub(crate) camera: Option<String>,
    /// Look from a place instead: a position in meters, then yaw, pitch and field of view in degrees
    #[arg(long, value_name = "X,Y,Z,YAW,PITCH,FOV", value_parser = Camera::try_parse, allow_hyphen_values = true, conflicts_with = "camera")]
    pub(crate) view: Option<Camera>,
    /// Blur what is out of focus as this f-number does, 0 for none [default: the camera's]
    #[arg(long, value_name = "N", value_parser = at_least_0, hide_short_help = true)]
    pub(crate) f_stop: Option<f32>,
    /// The distance in focus, in meters [default: the camera's]
    #[arg(long, value_name = "M", value_parser = above_0, hide_short_help = true)]
    pub(crate) focus: Option<f32>,
    /// The share of each frame's time that the shutter is open, which blurs motion, 0 for none
    #[arg(long, value_name = "SHARE", default_value = "0.5", value_parser = parse_share, hide_short_help = true)]
    pub(crate) shutter: f32,
}

#[derive(Args)]
#[command(next_help_heading = "Light and exposure")]
pub(crate) struct Light {
    /// Turn the scene's sun to this elevation and azimuth in degrees, the azimuth clockwise from -Z,
    /// or add one
    #[arg(long, value_name = "ELEVATION,AZIMUTH", value_parser = parse_numbers::<2>, allow_hyphen_values = true)]
    pub(crate) sun: Option<[f64; 2]>,
    /// Light the scene with this .hdr or .exr panorama in place of the sky
    #[arg(long, value_name = "FILE", value_parser = file)]
    pub(crate) dome: Option<PathBuf>,
    /// Leave out the sky and its haze, as in a scene that has a dome light
    #[arg(long)]
    pub(crate) no_sky: bool,
    /// Add fog of this density per meter at the ground, thinning by e over FALLOFF meters
    #[arg(long, value_name = "DENSITY,FALLOFF", value_parser = parse_fog, hide_short_help = true)]
    pub(crate) fog: Option<HeightFog>,
    /// Show the scene's lighting on matte gray surfaces, preserving glass and hair
    #[arg(long, hide_short_help = true)]
    pub(crate) clay: bool,
    /// A fixed exposure [default: automatic]
    #[arg(long, value_name = "EV", allow_hyphen_values = true)]
    pub(crate) ev100: Option<f32>,
    /// Stops brighter than the exposure, or darker below 0
    #[arg(
        long,
        value_name = "STOPS",
        default_value_t = 0.0,
        allow_hyphen_values = true,
        hide_short_help = true
    )]
    pub(crate) exposure_offset: f32,
    /// Adapt to the color of the light, as eyes and cameras do
    #[arg(long, hide_short_help = true)]
    pub(crate) white_balance: bool,
}

#[derive(Args)]
#[command(next_help_heading = "Motion")]
pub(crate) struct Motion {
    /// Leave the bodies where the scene puts them
    #[arg(long)]
    pub(crate) no_physics: bool,
    /// Start the animation over when it ends
    #[arg(long = "loop")]
    pub(crate) looping: bool,
    /// Play this many times as fast
    #[arg(long, value_name = "TIMES", default_value = "1", value_parser = above_0, hide_short_help = true)]
    pub(crate) speed: f32,
    /// The clip to play on each skeleton that has several, by a part of its name [default: the first]
    #[arg(long, value_name = "NAME", hide_short_help = true)]
    pub(crate) clip: Option<String>,
    /// Steps of the physics each second
    #[arg(long, value_name = "HZ", default_value = "60", value_parser = above_0, hide_short_help = true)]
    pub(crate) physics_rate: f32,
}

#[derive(Args)]
#[command(next_help_heading = "Quality")]
pub(crate) struct Quality {
    /// How each frame renders
    #[arg(long, value_name = "HOW", default_value = "realtime")]
    pub(crate) quality: Level,
    /// The most bounces of light [default: 64 for reference, else what real time takes]
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(..=i64::from(MAX_BOUNCES)), hide_short_help = true)]
    pub(crate) bounces: Option<u32>,
    /// Caustic photons in each sample of the reference, 0 for none
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(..=i64::from(MAX_PHOTONS)), hide_short_help = true)]
    pub(crate) photons: Option<u32>,
    /// What denoises and upscales real time: off, native, upscale, quality, balanced, performance or
    /// ultra-performance [default: upscale]
    #[arg(long, value_name = "MODE", value_parser = orr_examples::parse_reconstruction, hide_short_help = true)]
    pub(crate) reconstruction: Option<Reconstruction>,
    /// Another number gives other noise
    #[arg(long, value_name = "N", default_value_t = 0, hide_short_help = true)]
    pub(crate) seed: u32,
}

impl Quality {
    /// Whether these go together.
    pub(crate) fn check(&self) -> Result<(), String> {
        let reference = self.quality == Level::Reference;
        if self.photons.is_some() && !reference {
            return Err("--photons is for --quality reference".into());
        }
        if self.reconstruction.is_some() && reference {
            return Err("--reconstruction isn't for --quality reference".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum Level {
    /// As real time, from fewer pixels, for a quick look
    Draft,
    /// As a game shows it, denoised
    Realtime,
    /// Path traced without shortcuts, the mean of many samples; slow
    Reference,
}

#[derive(Args)]
pub(crate) struct Render {
    #[command(flatten)]
    pub(crate) source: Source,
    /// A film (.mp4, .mov, .mkv), one image (.png, .exr) or numbered images (shot.####.png)
    #[arg(short, long, value_name = "FILE", value_parser = file)]
    pub(crate) out: PathBuf,
    /// Seconds of film [default: as long as the camera's path, the animation, or 10]
    #[arg(long, value_name = "SECONDS", value_parser = parse_seconds)]
    pub(crate) duration: Option<f64>,
    /// Render only these frames, counted from 0 at the start of the scene
    #[arg(long, value_name = "FIRST-LAST", value_parser = parse_frames, conflicts_with = "duration")]
    pub(crate) frames: Option<[u64; 2]>,
    /// Frames per second of film
    #[arg(long, value_name = "N", default_value_t = 30, value_parser = clap::value_parser!(u32).range(1..))]
    pub(crate) fps: u32,
    /// The time of a single image, in seconds from the start
    #[arg(long, value_name = "SECONDS", default_value = "0", value_parser = parse_seconds)]
    pub(crate) time: f64,
    /// Circle the scene once, in 18 seconds or as long as --duration says
    #[arg(long, conflicts_with_all = ["camera", "view", "path"])]
    pub(crate) orbit: bool,
    /// Move the camera as a file says, whose lines are SECONDS X,Y,Z,YAW,PITCH,FOV
    #[arg(long, value_name = "FILE", value_parser = file, conflicts_with_all = ["camera", "view"])]
    pub(crate) path: Option<PathBuf>,
    /// Samples in each frame of the reference [default: 1024]
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub(crate) samples: Option<u32>,
    /// End a frame of the reference after this long, with the samples it has by then
    #[arg(long, value_name = "SECONDS", value_parser = parse_seconds)]
    pub(crate) time_limit: Option<f64>,
    /// Show a component of the light, a surface property or the geometry rays meet
    #[arg(long, value_name = "PASS", hide_short_help = true)]
    pub(crate) pass: Option<Pass>,
    /// Frames rendered first and left out, while light and exposure settle [default: 60, or 15 for
    /// draft and 30 for reference]
    #[arg(long, value_name = "N", hide_short_help = true)]
    pub(crate) settle: Option<u32>,
    /// Make the film HDR10
    #[arg(long, hide_short_help = true)]
    pub(crate) hdr: bool,
    /// Leave numbered images that are already there as they are
    #[arg(long)]
    pub(crate) resume: bool,
    /// Render only the Kth of N parts of the numbered images, to split them between machines
    #[arg(long, value_name = "K/N", value_parser = parse_chunk, hide_short_help = true)]
    pub(crate) chunk: Option<[u64; 2]>,
    /// The ffmpeg that encodes a film, 7.1 or newer
    #[arg(long, value_name = "FILE", default_value = FFMPEG, value_parser = file)]
    pub(crate) ffmpeg: PathBuf,
    /// Print what was written as JSON
    #[arg(long, hide_short_help = true)]
    pub(crate) json: bool,
    #[command(flatten)]
    pub(crate) look: Look,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum Pass {
    /// The fraction of each pixel covered by triangle edges
    Edges,
    /// Gray triangles under a white sky
    Lit,
    /// A color per traced cluster
    Clusters,
    /// The shading normal in view space, from 0 to 1
    #[value(alias = "normals")]
    ViewNormal,
    /// Base color, including metals, seen through glass
    Albedo,
    /// The color of diffuse and subsurface reflection
    DiffuseAlbedo,
    /// The color of specular reflection
    SpecularAlbedo,
    /// The shading normal, from 0 to 1
    Normal,
    /// The roughness
    Roughness,
    /// Light that comes straight from what emits it
    Direct,
    /// Light that bounced on its way
    Indirect,
    /// Light that fog and haze scatter
    Media,
    /// Light that subsurface materials let through
    Subsurface,
    /// Light that glass and mirrors focus
    Caustics,
}

#[derive(Args)]
pub(crate) struct View {
    #[command(flatten)]
    pub(crate) source: Source,
    /// How fast the keys move, in meters per second
    #[arg(long, value_name = "M/S", default_value = "2", value_parser = above_0)]
    pub(crate) move_speed: f32,
    #[command(flatten)]
    pub(crate) look: Look,
}

#[derive(Args)]
pub(crate) struct Info {
    #[command(flatten)]
    pub(crate) source: Source,
    /// Print JSON
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Args)]
pub(crate) struct Cook {
    /// A .usd, .usda, .usdc, .usdz, .gltf or .glb file, or a .toml manifest of what to cook
    #[arg(value_name = "SCENE", value_parser = file)]
    pub(crate) file: PathBuf,
    /// The .orr file to write; a manifest names its own [default: SCENE with .orr for its extension]
    #[arg(short, long, value_name = "FILE", value_parser = file)]
    pub(crate) out: Option<PathBuf>,
    #[command(flatten)]
    pub(crate) usd: Usd,
    /// How long to compress textures for
    #[arg(long, value_name = "HOW", default_value = "fast")]
    pub(crate) quality: Effort,
    /// Threads to use [default: one per core]
    #[arg(long, value_name = "N")]
    pub(crate) jobs: Option<usize>,
    /// Fail if the scene has anything that orr leaves out
    #[arg(long)]
    pub(crate) strict: bool,
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum Effort {
    Ultrafast,
    Veryfast,
    Fast,
    Basic,
    Slow,
    Veryslow,
}

impl From<Effort> for CookQuality {
    fn from(effort: Effort) -> Self {
        match effort {
            Effort::Ultrafast => Self::UltraFast,
            Effort::Veryfast => Self::VeryFast,
            Effort::Fast => Self::Fast,
            Effort::Basic => Self::Basic,
            Effort::Slow => Self::Slow,
            Effort::Veryslow => Self::VerySlow,
        }
    }
}

#[derive(Args)]
pub(crate) struct Verify {
    /// The .orr file
    #[arg(value_parser = file)]
    pub(crate) file: PathBuf,
}

#[derive(Args)]
pub(crate) struct Probe {
    #[command(flatten)]
    pub(crate) source: Source,
    /// The pixel, from the top left
    #[arg(long, value_name = "X,Y", value_parser = parse_pixel)]
    pub(crate) pixel: [u32; 2],
    /// The time, in seconds from the start of the scene
    #[arg(long, value_name = "SECONDS", default_value = "0", value_parser = parse_seconds)]
    pub(crate) time: f64,
    #[command(flatten)]
    pub(crate) look: Look,
}

#[derive(Args)]
pub(crate) struct Compare {
    /// The image as it should be, a .png or an .exr
    #[arg(value_parser = file)]
    pub(crate) reference: PathBuf,
    /// The image to judge
    #[arg(value_parser = file)]
    pub(crate) image: PathBuf,
    /// Write a map of the differences to this .png
    #[arg(short, long, value_name = "FILE", value_parser = file)]
    pub(crate) out: Option<PathBuf>,
    /// Fail if the mean difference is over this, from 0 to 1
    #[arg(long, value_name = "MEAN", value_parser = parse_share)]
    pub(crate) max: Option<f32>,
    /// Print JSON
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Args)]
pub(crate) struct Bench {
    #[command(flatten)]
    pub(crate) source: Source,
    /// Frames to time
    #[arg(long, value_name = "N", default_value_t = 600, value_parser = clap::value_parser!(u32).range(1..))]
    pub(crate) frames: u32,
    /// Print JSON
    #[arg(long)]
    pub(crate) json: bool,
    #[command(flatten)]
    pub(crate) look: Look,
}

#[derive(Args)]
pub(crate) struct Doctor {
    /// The ffmpeg to check
    #[arg(long, value_name = "FILE", default_value = FFMPEG, value_parser = file)]
    pub(crate) ffmpeg: PathBuf,
    /// Print JSON
    #[arg(long)]
    pub(crate) json: bool,
}

/// A path from where the user is, which isn't where `bazel run` starts a program.
fn file(text: &str) -> Result<PathBuf, Infallible> {
    let path = PathBuf::from(text);
    let from = std::env::var_os("BUILD_WORKING_DIRECTORY");
    Ok(match from.map(PathBuf::from) {
        Some(from) if text != FFMPEG => from.join(path),
        _ => path,
    })
}

fn parse_numbers<const N: usize>(text: &str) -> Result<[f64; N], String> {
    let numbers = text
        .split(',')
        .map(|n| match n.trim().parse() {
            Ok(v) if f64::is_finite(v) => Ok(v),
            _ => Err(format!("{n:?} is no number")),
        })
        .collect::<Result<Vec<f64>, _>>()?;
    let count = numbers.len();
    (numbers.try_into()).map_err(|_| format!("it takes {N} numbers, not {count}"))
}

fn parse_pixel(text: &str) -> Result<[u32; 2], String> {
    let sides = text.split_once(',');
    let pixel = sides.and_then(|(x, y)| Some([x.trim().parse().ok()?, y.trim().parse().ok()?]));
    pixel.ok_or_else(|| "it takes a column and a row, such as 960,540".into())
}

fn parse_seconds(text: &str) -> Result<f64, String> {
    let seconds = text.strip_suffix('s').unwrap_or(text).parse().ok();
    let seconds = seconds.filter(|s: &f64| s.is_finite() && *s >= 0.0);
    seconds.ok_or_else(|| "it takes seconds, such as 2.5".into())
}

fn parse_frames(text: &str) -> Result<[u64; 2], String> {
    let (first, last) = text.split_once('-').unwrap_or((text, text));
    match (first.parse(), last.parse()) {
        (Ok(first), Ok(last)) if first <= last => Ok([first, last]),
        _ => Err("it takes a first and a last frame, such as 0-239".into()),
    }
}

fn parse_chunk(text: &str) -> Result<[u64; 2], String> {
    match text.split_once('/').map(|(k, n)| (k.parse(), n.parse())) {
        Some((Ok(k), Ok(n))) if (1..=n).contains(&k) => Ok([k, n]),
        _ => Err("it takes a part and how many there are, such as 3/10".into()),
    }
}

fn parse_fog(text: &str) -> Result<HeightFog, String> {
    let [density, falloff_height] = parse_numbers(text)?.map(|n| n as f32);
    if density < 0.0 || falloff_height <= 0.0 {
        return Err("the density is 0 or more and the falloff above 0".into());
    }
    Ok(HeightFog {
        density,
        falloff_height,
        ..crate::panel::FOG
    })
}

fn parse_variant(text: &str) -> Result<VariantSelection, String> {
    let parts = text.split_once(':').and_then(|(prim, choice)| {
        let (set, selection) = choice.split_once('=')?;
        Some((prim, set, selection))
    });
    match parts {
        Some((prim, set, selection)) if prim.starts_with('/') => Ok(VariantSelection {
            prim: prim.into(),
            set: set.into(),
            selection: selection.into(),
        }),
        _ => {
            Err("it takes a prim's path, a set and a variant, such as /World/Tree:size=tall".into())
        }
    }
}

fn number(text: &str, holds: impl Fn(f32) -> bool, wants: &str) -> Result<f32, String> {
    let number = text.parse().ok().filter(|n: &f32| n.is_finite());
    (number.filter(|n| holds(*n))).ok_or_else(|| format!("it takes a number {wants}"))
}

fn at_least_0(text: &str) -> Result<f32, String> {
    number(text, |n| n >= 0.0, "of 0 or more")
}

fn above_0(text: &str) -> Result<f32, String> {
    number(text, |n| n > 0.0, "above 0")
}

fn parse_share(text: &str) -> Result<f32, String> {
    number(text, |n| (0.0..=1.0).contains(&n), "from 0 to 1")
}
