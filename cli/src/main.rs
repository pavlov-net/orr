//! `orr`: renders a scene without a window, shows it in one, or says what it holds. Whatever the
//! scene has plays: its clips, its physics and its moving instances.

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a command-line tool reports on its standard streams"
)]

mod play;
mod render;
mod scene;

use std::error::Error;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use orr::math::DVec3;

type Result<T, E = Box<dyn Error>> = std::result::Result<T, E>;

/// Renders and plays USD, glTF and cooked orr scenes.
#[derive(Parser)]
#[command(name = "orr")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Render a scene to a film or an image, without a window
    Render(Render),
    /// Play a scene in a window: WASD, Q and E move, the right mouse button looks, space pauses
    View(View),
    /// List what a scene holds
    Info(Source),
}

/// Which scene.
#[derive(Args)]
struct Source {
    /// A .usd, .usda, .usdc, .usdz, .gltf, .glb or .orr file
    #[arg(value_name = "SCENE", required_unless_present = "scene")]
    file: Option<PathBuf>,
    /// The same as SCENE
    #[arg(long, value_name = "FILE", conflicts_with = "file")]
    scene: Option<PathBuf>,
    /// The scene to take from an .orr file that holds several
    #[arg(long, value_name = "NAME")]
    asset: Option<String>,
}

impl Source {
    fn path(&self) -> &PathBuf {
        let given = self.file.as_ref().or(self.scene.as_ref());
        given.expect("clap requires one of them")
    }
}

/// How a scene plays and what is seen of it.
#[derive(Args)]
struct Look {
    /// The camera to look through, by its name or the end of its path [default: the first, or one
    /// that frames the scene]
    #[arg(long, value_name = "NAME")]
    camera: Option<String>,
    /// Look from a place instead: a position in meters, then yaw, pitch and field of view in degrees
    #[arg(long, value_name = "X,Y,Z,YAW,PITCH,FOV", value_parser = parse_view, allow_hyphen_values = true, conflicts_with = "camera")]
    view: Option<Eye>,
    /// The size of the image in pixels [default: 1920 wide, and as tall as the camera's shape makes it]
    #[arg(long, value_name = "WxH", value_parser = parse_size)]
    size: Option<[u32; 2]>,
    /// A fixed exposure [default: automatic]
    #[arg(long, value_name = "EV", allow_hyphen_values = true)]
    ev100: Option<f32>,
    /// Leave the bodies where the scene puts them
    #[arg(long)]
    no_physics: bool,
    /// Start the animation over when it ends
    #[arg(long = "loop")]
    looping: bool,
}

#[derive(Args)]
struct Render {
    #[command(flatten)]
    source: Source,
    /// A film (.mp4, .mov, .mkv), one image (.png, .exr) or numbered images (shot.####.png)
    #[arg(short, long, value_name = "FILE")]
    out: PathBuf,
    /// Seconds of film [default: as long as the animation, or 10]
    #[arg(long, value_name = "SECONDS", value_parser = parse_seconds)]
    duration: Option<f64>,
    /// Frames per second of film
    #[arg(long, value_name = "N", default_value_t = 30, value_parser = clap::value_parser!(u32).range(1..))]
    fps: u32,
    /// The time of a single image, in seconds from the start
    #[arg(long, value_name = "SECONDS", default_value = "0", value_parser = parse_seconds)]
    time: f64,
    /// Frames rendered first and left out, while light and exposure settle
    #[arg(long, value_name = "N", default_value_t = 60)]
    settle: u32,
    /// Circle the scene
    #[arg(long, conflicts_with_all = ["camera", "view"])]
    orbit: bool,
    /// The ffmpeg that encodes a film, 7.1 or newer
    #[arg(long, value_name = "FILE", default_value = "ffmpeg")]
    ffmpeg: PathBuf,
    #[command(flatten)]
    look: Look,
}

#[derive(Args)]
struct View {
    #[command(flatten)]
    source: Source,
    #[command(flatten)]
    look: Look,
}

/// A place to look from, its angles in radians.
#[derive(Clone, Copy, Debug)]
struct Eye {
    position: DVec3,
    yaw: f32,
    pitch: f32,
    fov_y: f32,
}

fn parse_view(text: &str) -> Result<Eye, String> {
    let numbers: Vec<f64> = text
        .split(',')
        .map(|n| n.trim().parse().map_err(|_| format!("{n} is no number")))
        .collect::<Result<_, _>>()?;
    let &[x, y, z, yaw, pitch, fov] = numbers.as_slice() else {
        return Err(format!("it takes 6 numbers, not {}", numbers.len()));
    };
    let angle = |degrees: f64| degrees.to_radians() as f32;
    Ok(Eye {
        position: DVec3::new(x, y, z),
        yaw: angle(yaw),
        pitch: angle(pitch),
        fov_y: angle(fov),
    })
}

fn parse_size(text: &str) -> Result<[u32; 2], String> {
    let sides = text.split_once('x').and_then(|(w, h)| {
        let side = |s: &str| s.parse().ok().filter(|&n: &u32| n > 0);
        Some([side(w)?, side(h)?])
    });
    sides.ok_or_else(|| "it takes a width and a height, such as 1920x1080".into())
}

fn parse_seconds(text: &str) -> Result<f64, String> {
    let seconds = text.strip_suffix('s').unwrap_or(text).parse().ok();
    let seconds = seconds.filter(|s: &f64| s.is_finite() && *s >= 0.0);
    seconds.ok_or_else(|| "it takes seconds, such as 2.5".into())
}

fn main() -> ExitCode {
    let ran = match Cli::parse().command {
        Command::Render(args) => render::render(&args),
        Command::View(args) => render::view(&args),
        Command::Info(source) => scene::info(&source),
    };
    match ran {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("orr: {e}");
            ExitCode::FAILURE
        }
    }
}
