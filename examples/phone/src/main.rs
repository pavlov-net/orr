//! orr's Sponza and forest examples as an iPhone app (A17 Pro, A18 or later, iOS 27). It shows
//! cooked scenes its bundle holds, `Sponza.orr` and the packs in `forest`, with kernels its bundle
//! holds, in `kernels`: a phone runs neither the cook nor the Slang compiler. `ios/build.sh` makes
//! them all, builds the app and installs it.
//!
//! One finger looks around, two walk, a tap goes to the next resolution MetalFX upscales from, and
//! a tap of two fingers to the other scene. The app opens on Sponza, or on the scene `--scene
//! sponza|forest` names. `--measure` times each resolution of Sponza in turn.
//!
//! The forest plants more and more trees until the memory iOS lets the app have is nearly full,
//! then stays as it is. What the overlay shows of that and of `--measure` goes to the log and to
//! `Documents/figures.txt`, each planting before it starts, as iOS ends an app that takes too much.
//!
//! On a Mac it runs in a window, from the executable's folder, with the right mouse button for the
//! tap of two fingers. macOS sets no such limit, so there the forest stops at `--memory-limit MIB`.

mod climb;
mod device;
mod figures;
mod forest;
mod sponza;
mod view;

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

use climb::{Climb, Progress};
use figures::Figures;
use view::{View, Which};

/// Seconds the overlay's figures cover.
const SHOWN_SECONDS: f64 = 1.0;
/// Seconds each resolution renders before `--measure` counts frames, and those it counts them for.
const SETTLE_SECONDS: f64 = 5.0;
const MEASURED_SECONDS: f64 = 15.0;
/// Pixels the fingers of a tap may move.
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
    // On the disk before the app goes on, which may end it.
    if let Err(e) = file.and_then(|mut f| writeln!(f, "{text}\n").and_then(|()| f.sync_all())) {
        log::warn!("{}: {e}", path.display());
    }
}

/// The value after `flag` on the command line.
fn argument(flag: &str) -> Option<String> {
    std::env::args().skip_while(|a| a != flag).nth(1)
}

/// Whether `e` is an allocation that found no memory, which a later one may find.
fn no_room(e: &orr::Error) -> bool {
    use orr::{Error, lighting, output, scene};
    let (Error::Scene(scene::Error::Gpu(gpu))
    | Error::Lighting(
        lighting::Error::Gpu(gpu) | lighting::Error::Scene(scene::Error::Gpu(gpu)),
    )
    | Error::Output(output::Error::Gpu(gpu))) = e
    else {
        return false;
    };
    matches!(gpu, orr::gpu::Error::OutOfMemory { .. })
}

/// `n` with commas between its thousands.
fn thousands(n: u32) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, d) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(d);
    }
    out
}

/// A touch that may be a tap.
struct Tap {
    /// Pixels its fingers have moved.
    moved: f64,
    fingers: usize,
}

struct App {
    window: Option<Window>,
    view: Option<View>,
    active: bool,
    mode: usize,
    measure: bool,
    memory_limit: Option<u64>,
    /// The forest's, while it is shown.
    climb: Option<Climb>,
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
    tap: Option<Tap>,
    cursor: PhysicalPosition<f64>,
}

impl App {
    fn new() -> Self {
        Self {
            window: None,
            view: None,
            active: false,
            mode: 1,
            measure: std::env::args().any(|a| a == "--measure"),
            memory_limit: argument("--memory-limit")
                .map(|v| v.parse().expect("--memory-limit takes MiB")),
            climb: None,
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

    /// Starts on the scene that the view shows now.
    fn shows(&mut self, which: Which) {
        let forest = which == Which::Forest;
        self.climb = forest.then(|| Climb::new(Instant::now()));
        self.measure &= !forest;
        // The trees get what memory a small view leaves.
        self.set_mode(usize::from(!forest && !self.measure));
    }

    fn switch(&mut self) {
        let Some(view) = &mut self.view else { return };
        let which = match view.which() {
            Which::Sponza => Which::Forest,
            Which::Forest => Which::Sponza,
        };
        view.show(which);
        self.measure = false;
        self.shows(which);
    }

    fn touch(&mut self, touch: &Touch) {
        let at = self.fingers.iter().position(|(id, _)| *id == touch.id);
        match touch.phase {
            TouchPhase::Started => {
                self.fingers.push((touch.id, touch.location));
                match (&mut self.tap, self.fingers.len()) {
                    (tap, 1) => {
                        *tap = Some(Tap {
                            moved: 0.0,
                            fingers: 1,
                        });
                    }
                    (Some(tap), n) => tap.fingers = n,
                    (None, _) => {}
                }
            }
            TouchPhase::Moved => {
                let Some(at) = at else { return };
                let was = std::mem::replace(&mut self.fingers[at].1, touch.location);
                let (x, y) = (touch.location.x - was.x, touch.location.y - was.y);
                if let Some(tap) = &mut self.tap {
                    tap.moved += x.hypot(y);
                }
                if let Some(v) = &mut self.view {
                    match self.fingers.len() {
                        1 => v.look(x as f32, y as f32),
                        // Each of two fingers brings half of what they move together.
                        n => v.walk(x as f32 / n as f32, y as f32 / n as f32),
                    }
                }
            }
            _ => {
                if let Some(at) = at {
                    self.fingers.remove(at);
                }
                if touch.phase != TouchPhase::Ended {
                    self.tap = None;
                }
                if self.fingers.is_empty()
                    && let Some(tap) = self.tap.take()
                    && tap.moved < TAP_PIXELS
                {
                    match tap.fingers {
                        1 => self.tapped(),
                        2 => self.switch(),
                        _ => {}
                    }
                }
            }
        }
    }

    fn tapped(&mut self) {
        // The climb measures what trees take, so the view keeps its size until it ends.
        if self.climb.as_ref().is_some_and(|c| c.ended.is_none()) {
            return;
        }
        self.measure = false;
        self.set_mode((self.mode + 1) % MODES.len());
    }

    fn frame(&mut self) {
        let (Some(window), Some(view)) = (&self.window, &mut self.view) else {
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
        let drawn = view.frame(
            [size.width, size.height],
            reconstruction,
            seconds,
            &self.text,
        );
        let since = (now - self.started).as_secs_f64();
        let drawn = match drawn {
            Ok(drawn) => drawn,
            Err(e) if no_room(&e) => {
                self.refused(&e.to_string());
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let Some((drawn, display)) = drawn else {
            self.text = format!("{since:.0} s, {}", view.waits_for());
            return;
        };
        if !self.shown {
            self.shown = true;
            note(&format!(
                "first image after {since:.1} s on {}",
                view.gpu_name()
            ));
        }
        self.figures.add(seconds, view.stats());
        if self.climb.as_ref().is_some_and(|c| c.ended.is_none()) {
            if let Some(e) = view.failed.take() {
                self.refused(&e);
                return;
            }
            self.climb(now, drawn.render_extent);
            return;
        }
        let mode_since = *self.mode_since.get_or_insert(now);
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
        let [used, left] = device::memory(self.memory_limit)
            .map(|m| m.map_or_else(|| "?".into(), |m| m.to_string()));
        let climbed = match (&self.climb, view.forest()) {
            (
                Some(Climb {
                    ended: Some(why), ..
                }),
                Some(forest),
            ) => {
                format!("{} trees, no more: {why}\n", thousands(forest.wanted()))
            }
            _ => String::new(),
        };
        self.text = format!(
            "{climbed}{name}: {w} x {h} to {} x {}, {}\n{:?}, peak {:.1} x paper white\n{}\n{used} MiB used, {left} MiB left, heat {}",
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

impl App {
    /// Goes on with the forest's climb after an image of it.
    fn climb(&mut self, now: Instant, [w, h]: [u32; 2]) {
        let (Some(view), Some(climb)) = (&mut self.view, &mut self.climb) else {
            return;
        };
        let [Some(used), Some(left)] = device::memory(self.memory_limit) else {
            climb.ended = Some("the OS sets no limit, and --memory-limit names none".into());
            return;
        };
        let loaded = view.forest_loaded();
        let ptlas = view.stats().rt.bytes >> 20;
        let Some(forest) = view.forest() else { return };
        let trees = forest.wanted();
        let progress = climb.look(now, used, loaded);
        if progress == Progress::Moving {
            self.figures = self.figures.next();
        }
        let figures = format!(
            "{} trees at {w} x {h}: {used} MiB used, {left} MiB left, GPU {:.1} ms, PTLAS {ptlas} MiB, heat {}",
            thousands(trees),
            self.figures.gpu_ms(),
            device::heat(),
        );
        self.text = format!(
            "{figures}\n{}",
            if loaded { "settling" } else { "loading trees" }
        );
        let next = match progress {
            Progress::Moving | Progress::Waiting => return,
            Progress::Stuck => Err("the last ones don't load".into()),
            Progress::Settled => {
                climb.next(now, trees, used, left, [forest.least(), forest.most()])
            }
        };
        note(&figures);
        match next {
            Ok(next) => {
                let next = forest.want(next);
                note(&format!("planting up to {} trees", thousands(next)));
            }
            Err(why) => climb.ended = Some(why),
        }
        if let Some(why) = &climb.ended {
            note(&format!("stopped at {} trees: {why}", thousands(trees)));
        }
        self.figures = self.figures.next();
    }

    /// Goes back to the trees that had room when an allocation finds none.
    fn refused(&mut self, e: &str) {
        let text = format!("no room: {e}");
        if let (Some(view), Some(climb)) = (&mut self.view, &mut self.climb)
            && climb.ended.is_none()
            && let Some(forest) = view.forest()
        {
            note(&format!(
                "{text}, planting up to {} trees",
                thousands(forest.wanted())
            ));
            forest.want(climb.stood());
            climb.ended = Some(text);
        } else if self.text != text {
            note(&text);
            self.text = text;
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            let attributes = Window::default_attributes().with_title("orr");
            #[cfg(target_os = "ios")]
            let attributes = attributes
                .with_valid_orientations(ValidOrientations::Landscape)
                .with_prefers_status_bar_hidden(true)
                .with_prefers_home_indicator_hidden(true);
            let window = event_loop.create_window(attributes).expect("window");
            #[cfg(target_os = "ios")]
            device::show(&window);
            let which = match argument("--scene").as_deref() {
                None | Some("sponza") => Which::Sponza,
                Some("forest") => Which::Forest,
                Some(s) => panic!("--scene takes sponza or forest, not {s}"),
            };
            self.view = Some(View::new(&window, which));
            self.window = Some(window);
            self.shows(which);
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
        if let Some(v) = &self.view {
            v.wait_idle();
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Touch(touch) => self.touch(&touch),
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Right,
                ..
            } => self.switch(),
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
        if let Some(v) = &self.view {
            v.wait_idle();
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
