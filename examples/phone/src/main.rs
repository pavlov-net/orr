//! orr's Sponza example as an iPhone app (A17 Pro, A18 or later, iOS 27). It shows a cooked scene
//! its bundle holds, `Sponza.orr`, with kernels its bundle holds, in `kernels`: a phone runs neither
//! the cook nor the Slang compiler. `ios/build.sh` makes both, builds the app and installs it.
//!
//! One finger looks around, two walk, and a tap goes to the next resolution MetalFX upscales from.
//! `--measure` times each resolution in turn, and writes what the overlay shows of it to the log
//! and to `Documents/figures.txt`. On a Mac it runs in a window, from the executable's folder.

mod device;
mod figures;
mod sponza;

use std::io::Write;
use std::time::Instant;

use orr::output::{Reconstruction, UpscaleMode, UpscaleQuality};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalPosition;
use winit::event::{ElementState, MouseButton, Touch, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
#[cfg(target_os = "ios")]
use winit::platform::ios::{ValidOrientations, WindowAttributesExtIOS};
use winit::window::{Window, WindowId};

use figures::Figures;
use sponza::Sponza;

/// Seconds the overlay's figures cover.
const SHOWN_SECONDS: f64 = 1.0;
/// Seconds each resolution renders before `--measure` counts frames, and those it counts them for.
const SETTLE_SECONDS: f64 = 5.0;
const MEASURED_SECONDS: f64 = 15.0;
/// Pixels a finger may move and still tap.
const TAP_PIXELS: f64 = 20.0;

/// The orr kernels the app draws with.
#[expect(unreachable_pub, reason = "the build script writes it for any crate")]
mod linked {
    include!(concat!(env!("OUT_DIR"), "/linked/orr_kernels.rs"));
}

/// The resolutions to upscale from, by name. The memory iOS lets an app have holds no view at a
/// phone's full resolution.
const MODES: [(&str, Reconstruction); 4] = [
    ("ultra performance", fixed(UpscaleMode::UltraPerformance)),
    ("performance", fixed(UpscaleMode::Performance)),
    ("balanced", fixed(UpscaleMode::Balanced)),
    ("quality", fixed(UpscaleMode::Quality)),
];

const fn fixed(mode: UpscaleMode) -> Reconstruction {
    Reconstruction::Upscale(UpscaleQuality::Fixed(mode))
}

/// Logs `text` and appends it to `Documents/figures.txt`, which a Mac reads off the phone.
fn note(text: &str) {
    log::info!("{text}");
    let path = device::home("Documents").join("figures.txt");
    let file = std::fs::File::options()
        .create(true)
        .append(true)
        .open(&path);
    if let Err(e) = file.and_then(|mut f| writeln!(f, "{text}\n")) {
        log::warn!("{}: {e}", path.display());
    }
}

struct App {
    window: Option<Window>,
    sponza: Option<Sponza>,
    active: bool,
    mode: usize,
    measure: bool,
    started: Instant,
    last: Option<Instant>,
    /// Since when the view has shown the mode it is in.
    mode_since: Option<Instant>,
    /// When the first image came, noted once.
    shown: bool,
    figures: Figures,
    text: String,
    /// The fingers down, with where each was last.
    fingers: Vec<(u64, PhysicalPosition<f64>)>,
    /// How far the finger that may tap has moved; none once a second one came down.
    tap: Option<f64>,
    cursor: PhysicalPosition<f64>,
}

impl App {
    fn new() -> Self {
        Self {
            window: None,
            sponza: None,
            active: false,
            mode: 1,
            measure: std::env::args().any(|a| a == "--measure"),
            started: Instant::now(),
            last: None,
            mode_since: None,
            shown: false,
            figures: Figures::default(),
            text: String::new(),
            fingers: Vec::new(),
            tap: None,
            cursor: PhysicalPosition::default(),
        }
    }

    fn set_mode(&mut self, mode: usize) {
        self.mode = mode;
        self.mode_since = None;
        self.figures = self.figures.next();
    }

    fn touch(&mut self, touch: &Touch) {
        let at = self.fingers.iter().position(|(id, _)| *id == touch.id);
        match touch.phase {
            TouchPhase::Started => {
                self.fingers.push((touch.id, touch.location));
                self.tap = (self.fingers.len() == 1).then_some(0.0);
            }
            TouchPhase::Moved => {
                let Some(at) = at else { return };
                let was = std::mem::replace(&mut self.fingers[at].1, touch.location);
                let (x, y) = (touch.location.x - was.x, touch.location.y - was.y);
                if let Some(moved) = &mut self.tap {
                    *moved += x.hypot(y);
                }
                if let Some(s) = &mut self.sponza {
                    match self.fingers.len() {
                        1 => s.look(x as f32, y as f32),
                        // Each of two fingers brings half of what they move together.
                        n => s.walk(x as f32 / n as f32, y as f32 / n as f32),
                    }
                }
            }
            _ => {
                if let Some(at) = at {
                    self.fingers.remove(at);
                }
                let tapped = self.tap.take().is_some_and(|moved| moved < TAP_PIXELS);
                if tapped && touch.phase == TouchPhase::Ended {
                    self.tapped();
                }
            }
        }
    }

    fn tapped(&mut self) {
        self.measure = false;
        self.set_mode((self.mode + 1) % MODES.len());
    }

    fn frame(&mut self) {
        let (Some(window), Some(sponza)) = (&self.window, &mut self.sponza) else {
            return;
        };
        let now = Instant::now();
        let seconds = self
            .last
            .replace(now)
            .map_or(0.0, |last| (now - last).as_secs_f64());
        let (name, reconstruction) = MODES[self.mode];
        // iOS leaves the safe area's margins out of the inner size, and a Mac adds the title bar to
        // the outer one.
        let size = cfg_select! {
            target_os = "ios" => window.outer_size(),
            _ => window.inner_size(),
        };
        let drawn = sponza.frame(
            [size.width, size.height],
            reconstruction,
            seconds,
            &self.text,
        );
        let since = (now - self.started).as_secs_f64();
        let Some((drawn, display)) = drawn else {
            self.text = format!("{since:.0} s, {}", sponza.waits_for());
            return;
        };
        if !self.shown {
            self.shown = true;
            note(&format!(
                "first image after {since:.1} s on {}",
                sponza.gpu_name()
            ));
        }
        let mode_since = *self.mode_since.get_or_insert(now);
        self.figures.add(seconds, sponza.stats());
        let settling = self.measure && (now - mode_since).as_secs_f64() < SETTLE_SECONDS;
        if settling && self.figures.seconds() >= SHOWN_SECONDS {
            self.figures = self.figures.next();
        }
        let period = if self.measure {
            MEASURED_SECONDS
        } else {
            SHOWN_SECONDS
        };
        if self.figures.seconds() < period {
            if settling {
                self.text = format!("{name}: settling");
            }
            return;
        }
        let [w, h] = drawn.render_extent;
        let [used, left] =
            device::memory().map(|m| m.map_or_else(|| "?".into(), |m| m.to_string()));
        self.text = format!(
            "{name}: {w} x {h} to {} x {}, {}\n{:?}, peak {:.1} x paper white\n{}\n{used} MiB used, {left} MiB left, heat {}",
            size.width,
            size.height,
            drawn
                .reconstruction
                .map_or_else(|| "no MetalFX".into(), |r| format!("{r:?}")),
            display.encoding,
            display.peak_nits / display.paper_white_nits,
            self.figures.summary(),
            device::heat(),
        );
        if self.measure {
            note(&format!("{} frames\n{}", self.figures.frames(), self.text));
            if self.mode + 1 == MODES.len() {
                self.measure = false;
                note("measured");
            }
            self.set_mode((self.mode + 1) % MODES.len());
        } else {
            self.figures = self.figures.next();
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            let attributes = Window::default_attributes().with_title("orr sponza");
            #[cfg(target_os = "ios")]
            let attributes = attributes
                .with_valid_orientations(ValidOrientations::Landscape)
                .with_prefers_status_bar_hidden(true)
                .with_prefers_home_indicator_hidden(true);
            let window = event_loop.create_window(attributes).expect("window");
            #[cfg(target_os = "ios")]
            device::show(&window);
            self.sponza = Some(Sponza::new(&window));
            self.window = Some(window);
            if self.measure {
                self.mode = 0;
            }
        }
        self.active = true;
        self.last = None;
        event_loop.set_control_flow(ControlFlow::Poll);
    }

    fn about_to_wait(&mut self, _: &ActiveEventLoop) {
        if self.active {
            self.frame();
        }
    }

    // iOS ends an app that has the GPU work from the background.
    fn suspended(&mut self, event_loop: &ActiveEventLoop) {
        event_loop.set_control_flow(ControlFlow::Wait);
        self.active = false;
        self.fingers.clear();
        if let Some(s) = &self.sponza {
            s.wait_idle();
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Touch(touch) => self.touch(&touch),
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                let phase = match state {
                    ElementState::Pressed => TouchPhase::Started,
                    ElementState::Released => TouchPhase::Ended,
                };
                self.mouse(phase);
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor = position;
                self.mouse(TouchPhase::Moved);
            }
            _ => {}
        }
    }

    fn exiting(&mut self, _: &ActiveEventLoop) {
        if let Some(s) = &self.sponza {
            s.wait_idle();
        }
        // SAFETY: `_exit` takes any status and does not return. Loading threads may still compile
        // pipelines, which nothing can interrupt.
        unsafe { libc::_exit(0) }
    }
}

impl App {
    /// The mouse as a finger, for a run on a Mac.
    fn mouse(&mut self, phase: TouchPhase) {
        self.touch(&Touch {
            device_id: winit::event::DeviceId::dummy(),
            phase,
            location: self.cursor,
            force: None,
            id: u64::MAX,
        });
    }
}

fn main() {
    env_logger::Builder::new()
        .parse_filters("info")
        .parse_default_env()
        .init();
    let event_loop = EventLoop::new().expect("event loop");
    event_loop.run_app(&mut App::new()).expect("event loop");
}
