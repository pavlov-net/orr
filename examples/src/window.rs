//! A winit window driven by the example's own frame loop: [`Window::pump`] handles pending
//! events between frames. One per process, since winit allows one event loop. An egui context
//! attached with [`Window::attach_egui`] takes the window's input first; what it takes reaches
//! neither the keys nor the look.
//!
//! One made with [`Window::for_run`] can write a film instead of opening (`--record`, see
//! [`crate::film`]).

use std::cell::{OnceCell, RefCell};
use std::collections::HashSet;
use std::time::Duration;

use orr::Renderer;
use orr::gpu::{Device, WindowExtent};
use orr::output::{Display, DisplayRequest};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::error::EventLoopError;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::PhysicalKey;
use winit::platform::pump_events::{EventLoopExtPumpEvents, PumpStatus};
use winit::raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::window::{CursorGrabMode, WindowAttributes, WindowId};

pub use winit::keyboard::KeyCode;

use crate::Options;
use crate::film::Film;
use crate::fly::Camera;
use crate::path::CameraPath;

struct App {
    /// Where a Wayland window's size goes. It holds the window's surface, so it drops first.
    extent: OnceCell<WindowExtent>,
    /// Taken when the event loop first resumes, which is when winit allows a window.
    attributes: Option<WindowAttributes>,
    window: Option<winit::window::Window>,
    closed: bool,
    keys: Vec<KeyCode>,
    held: HashSet<KeyCode>,
    /// Whether the left mouse button is down in the window.
    dragging: bool,
    /// Whether the right mouse button is.
    looking: bool,
    /// Whether a left click locks the pointer ([`Window::lock_on_click`]).
    locks: bool,
    /// Whether the pointer is locked to the window, hidden, and looks around.
    locked: bool,
    /// Pointer motion while looking, in device units, since the last take.
    look: [f64; 2],
    /// The pointer in the client area, in physical pixels; none outside it.
    cursor: Option<[f64; 2]>,
    egui: Option<egui_winit::State>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(a) = self.attributes.take() {
            self.window = Some(event_loop.create_window(a).expect("window"));
        }
    }

    fn window_event(&mut self, _: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let taken = match (&mut self.egui, &self.window) {
            (Some(egui), Some(window)) => egui.on_window_event(window, &event).consumed,
            _ => false,
        };
        match event {
            WindowEvent::CloseRequested | WindowEvent::Destroyed => self.closed = true,
            WindowEvent::Resized(size) => {
                if let Some(extent) = self.extent.get() {
                    extent.set(size.into());
                }
            }
            WindowEvent::KeyboardInput {
                event,
                is_synthetic: false,
                ..
            } if !taken || event.state == ElementState::Released => {
                if let PhysicalKey::Code(key) = event.physical_key {
                    if event.state == ElementState::Released {
                        self.held.remove(&key);
                    } else if key == KeyCode::Escape && self.locked {
                        self.lock(false);
                    } else if !event.repeat {
                        self.held.insert(key);
                        self.keys.push(key);
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. }
                if !taken || state == ElementState::Released =>
            {
                let down = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => {
                        self.dragging = down;
                        if down && self.locks {
                            self.lock(true);
                        }
                    }
                    MouseButton::Right => self.looking = down,
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor = Some([position.x, position.y]);
            }
            WindowEvent::CursorLeft { .. } => self.cursor = None,
            // Keys and buttons released elsewhere send no event here.
            WindowEvent::Focused(false) => {
                self.held.clear();
                self.dragging = false;
                self.looking = false;
                self.lock(false);
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _: &ActiveEventLoop, _: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta: (x, y) } = event
            && (self.looking || self.locked)
        {
            self.look[0] += x;
            self.look[1] += y;
        }
    }
}

impl App {
    /// Locks the pointer to the window and hides it, or frees it.
    fn lock(&mut self, lock: bool) {
        let Some(w) = self.window.as_ref().filter(|_| lock != self.locked) else {
            return;
        };
        let mode = if lock {
            CursorGrabMode::Locked
        } else {
            CursorGrabMode::None
        };
        match w.set_cursor_grab(mode) {
            Ok(()) => {
                w.set_cursor_visible(!lock);
                self.locked = lock;
            }
            Err(e) => log::warn!("pointer lock: {e}"),
        }
    }
}

/// A resizable window, closed when dropped. It shows without taking focus at the first
/// [`Window::pump`] and hides as soon as it is closed: Windows calls a window that goes five
/// seconds without a pump not responding, and neither loading nor teardown pumps it.
pub struct Window {
    app: App,
    /// `None` where it writes a film.
    event_loop: Option<EventLoop<()>>,
    film: Option<RefCell<Film>>,
    title: String,
    compiling: u32,
    shown: bool,
}

/// Whether windows open behind every other window, for runs nobody is watching:
/// `ORR_WINDOW_BEHIND=1`.
fn behind() -> bool {
    std::env::var_os("ORR_WINDOW_BEHIND").is_some_and(|v| v == "1")
}

/// Shows a hidden window at the bottom of the window order.
fn show_behind(window: &winit::window::Window) {
    #[cfg(windows)]
    window.set_window_level(winit::window::WindowLevel::AlwaysOnBottom);
    window.set_visible(true);
}

impl Window {
    /// Opens a window whose client area is `width` x `height` physical pixels.
    pub fn new(title: &str, width: u32, height: u32) -> Self {
        Self::try_new(title, width, height).expect("event loop")
    }

    /// [`Window::new`], or why this machine shows no windows.
    pub fn try_new(title: &str, width: u32, height: u32) -> Result<Self, EventLoopError> {
        let attributes = WindowAttributes::default()
            .with_title(title)
            .with_inner_size(PhysicalSize::new(width, height))
            .with_visible(false)
            .with_active(false);
        let mut w = Self::closed(title);
        w.event_loop = Some(EventLoop::new()?);
        w.app.attributes = Some(attributes);
        while w.app.window.is_none() {
            assert!(w.pump_events(), "the window closed while opening");
        }
        Ok(w)
    }

    /// The window of a run with `options`, whose client area is `extent` physical pixels. With
    /// `--record` none opens, and what the run draws goes into a film ([`crate::film`]).
    pub fn for_run(options: &Options, title: &str, extent: [u32; 2]) -> Self {
        Self::for_run_along(options, title, extent, None)
    }

    /// [`Window::for_run`], with the way a film's camera takes as [`Camera::fly`] moves it.
    pub fn for_run_along(
        options: &Options,
        title: &str,
        extent: [u32; 2],
        path: Option<CameraPath>,
    ) -> Self {
        match Film::new(options, extent, path) {
            Some(film) => Self {
                film: Some(RefCell::new(film)),
                ..Self::closed(title)
            },
            None => Self::new(title, extent[0], extent[1]),
        }
    }

    fn closed(title: &str) -> Self {
        Window {
            app: App {
                extent: OnceCell::new(),
                attributes: None,
                window: None,
                closed: false,
                keys: Vec::new(),
                held: HashSet::new(),
                dragging: false,
                looking: false,
                locks: false,
                locked: false,
                look: [0.0; 2],
                cursor: None,
                egui: None,
            },
            event_loop: None,
            film: None,
            title: title.to_owned(),
            compiling: 0,
            shown: false,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_input(held: &[KeyCode], look: [f64; 2]) -> Self {
        let mut window = Self::closed("");
        window.app.held.extend(held);
        window.app.look = look;
        window
    }

    /// Handles pending events without waiting; false once the window was closed.
    pub fn pump(&mut self) -> bool {
        if !self.shown {
            self.shown = true;
            if behind() {
                show_behind(self.window());
            } else {
                self.window().set_visible(true);
            }
        }
        let open = self.pump_events();
        if !open {
            self.window().set_visible(false);
        }
        open
    }

    fn pump_events(&mut self) -> bool {
        let event_loop = self.event_loop.as_mut().expect("event loop");
        let status = event_loop.pump_app_events(Some(Duration::ZERO), &mut self.app);
        !self.app.closed && matches!(status, PumpStatus::Continue)
    }

    /// The keys pressed since the last call, in order.
    pub fn take_keys(&mut self) -> Vec<KeyCode> {
        std::mem::take(&mut self.app.keys)
    }

    /// Whether `key` is down.
    pub fn held(&self, key: KeyCode) -> bool {
        self.app.held.contains(&key)
    }

    /// 1 while `plus` alone is down, -1 while `minus` alone is, else 0.
    pub fn axis(&self, plus: KeyCode, minus: KeyCode) -> f32 {
        f32::from(u8::from(self.held(plus))) - f32::from(u8::from(self.held(minus)))
    }

    /// Whether the left mouse button is down, pressed in the window.
    pub fn dragging(&self) -> bool {
        self.app.dragging
    }

    /// Has a left click in the window lock the pointer on macOS, where a trackpad has no right
    /// button to drag with: it is hidden and looks around until Escape, or until the window loses
    /// focus. For an example that gives the left button no use of its own.
    #[must_use]
    pub fn lock_on_click(mut self) -> Self {
        self.app.locks = cfg!(target_os = "macos");
        self
    }

    /// Pointer motion, in device units, while the right mouse button was down or the pointer was
    /// locked since the last call.
    pub fn take_look(&mut self) -> [f64; 2] {
        std::mem::take(&mut self.app.look)
    }

    /// The pixel under the pointer, in physical pixels of the client area; none while the
    /// pointer is outside it.
    pub fn cursor(&self) -> Option<[u32; 2]> {
        let [x, y] = self.app.cursor?;
        (x >= 0.0 && y >= 0.0).then_some([x as u32, y as u32])
    }

    /// Passes the window's input to `ctx` from the next [`Window::pump`] on.
    pub fn attach_egui(&mut self, ctx: egui::Context) {
        let window = self.window();
        let state = egui_winit::State::new(
            ctx,
            egui::ViewportId::ROOT,
            window,
            Some(window.scale_factor() as f32),
            window.theme(),
            None,
        );
        self.app.egui = Some(state);
    }

    /// Runs `ui` on the input the attached egui context has had since the last call, and
    /// applies what it asks of the window, such as its cursor.
    pub fn run_egui(&mut self, ui: impl FnOnce(egui::RawInput) -> egui::PlatformOutput) {
        let window = self.app.window.as_ref().expect("window");
        let egui = self.app.egui.as_mut().expect("an attached egui context");
        let output = ui(egui.take_egui_input(window));
        egui.handle_platform_output(window, output);
    }

    /// [`Window::pump`], saying in the title how many path tracing kernels are still compiling
    /// while the view is black. False too once a film is written.
    pub fn pump_showing_paths(&mut self, renderer: &Renderer) -> bool {
        if let Some(film) = &mut self.film {
            let going = film.get_mut().step(renderer);
            if !going && let Some(film) = self.film.take() {
                film.into_inner().finish();
            }
            return going;
        }
        let outstanding = renderer.paths_outstanding();
        if outstanding != self.compiling {
            self.compiling = outstanding;
            self.show_title();
        }
        self.pump()
    }

    /// Sets the title; [`Window::pump_showing_paths`] adds to it while kernels compile.
    pub fn set_title(&mut self, title: &str) {
        self.title = title.to_owned();
        self.show_title();
    }

    fn show_title(&self) {
        let title = match self.compiling {
            0 => self.title.clone(),
            n => format!("{} (compiling, {n} kernels left)", self.title),
        };
        self.window().set_title(&title);
    }

    /// Asks for a client area of `width` x `height` physical pixels.
    pub fn resize(&mut self, width: u32, height: u32) {
        let _ = self
            .window()
            .request_inner_size(PhysicalSize::new(width, height));
    }

    /// Whether this frame is a film's first, after those that let it settle.
    pub fn starts_film(&self) -> bool {
        self.film.as_ref().is_some_and(|f| f.borrow().starts())
    }

    /// Where a film's camera is in this frame, if it goes along a path.
    pub fn film_camera(&self) -> Option<Camera> {
        self.film.as_ref()?.borrow().camera()
    }

    /// The window's display, which follows its size from then on, or a film's, which `request`
    /// doesn't change. A window has one.
    pub fn open_display(
        &self,
        gpu: &Device,
        request: &DisplayRequest,
        frames_in_flight: u32,
    ) -> Display {
        if let Some(film) = &self.film {
            return film.borrow_mut().open_display(gpu, frames_in_flight);
        }
        let display = Display::new(
            gpu,
            self.window()
                .window_handle()
                .expect("window handle")
                .as_raw(),
            self.window()
                .display_handle()
                .expect("display handle")
                .as_raw(),
            request,
            frames_in_flight,
        )
        .expect("display");
        let extent = display.window_extent().expect("a window's display").clone();
        extent.set(self.window().inner_size().into());
        assert!(
            self.app.extent.set(extent).is_ok(),
            "one display per window"
        );
        display
    }

    fn window(&self) -> &winit::window::Window {
        self.app.window.as_ref().expect("window")
    }
}
