//! A plain X11 or Wayland window for swapchain tests, through winit, which picks Wayland where
//! both are offered. The thread that creates the first window makes them all.

use std::cell::RefCell;
use std::time::{Duration, Instant};

use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::platform::pump_events::EventLoopExtPumpEvents;
use winit::window::{WindowAttributes, WindowId};

/// How long the window system has to show or resize a window.
const TIMEOUT: Duration = Duration::from_secs(5);

thread_local! {
    /// winit allows one per process.
    static EVENTS: RefCell<EventLoop<()>> =
        RefCell::new(EventLoop::new().expect("an X11 or Wayland display"));
}

/// Makes `window` from `attributes`, then notes whether it was asked to close.
#[derive(Default)]
struct App {
    attributes: Option<WindowAttributes>,
    window: Option<winit::window::Window>,
    closed: bool,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, _: &ActiveEventLoop) {}

    fn about_to_wait(&mut self, events: &ActiveEventLoop) {
        if let Some(attributes) = self.attributes.take() {
            self.window = Some(events.create_window(attributes).expect("window"));
        }
    }

    fn window_event(&mut self, _: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        let own = self.window.as_ref().is_some_and(|w| w.id() == id);
        self.closed |= own && matches!(event, WindowEvent::CloseRequested);
    }
}

/// A titled, resizable window that doesn't ask for focus.
pub struct Window {
    app: App,
}

impl Window {
    /// Opens a window whose client area is `width` x `height` pixels.
    pub fn new(title: &str, width: i32, height: i32) -> Window {
        let attributes = WindowAttributes::default()
            .with_title(title)
            .with_inner_size(PhysicalSize::new(width, height))
            .with_active(false);
        let mut w = Window {
            app: App {
                attributes: Some(attributes),
                ..App::default()
            },
        };
        w.pump_until(|w| w.app.window.is_some());
        w
    }

    fn pump_until(&mut self, done: impl Fn(&Self) -> bool) {
        let start = Instant::now();
        loop {
            self.pump();
            if done(self) {
                return;
            }
            assert!(start.elapsed() < TIMEOUT, "the window system didn't answer");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn window(&self) -> &winit::window::Window {
        self.app.window.as_ref().expect("made by `new`")
    }

    pub fn window_handle(&self) -> RawWindowHandle {
        self.window().window_handle().unwrap().as_raw()
    }

    pub fn display_handle(&self) -> RawDisplayHandle {
        self.window().display_handle().unwrap().as_raw()
    }

    /// Handles pending events; false once the window was asked to close.
    pub fn pump(&mut self) -> bool {
        EVENTS.with_borrow_mut(|events| {
            events.pump_app_events(Some(Duration::ZERO), &mut self.app);
        });
        !self.app.closed
    }

    /// Resizes the client area to `width` x `height` pixels.
    pub fn resize(&mut self, width: i32, height: i32) {
        let _ = self
            .window()
            .request_inner_size(PhysicalSize::new(width, height));
        self.pump_until(|w| w.client_size() == [width as u32, height as u32]);
    }

    /// The client area in pixels.
    pub fn client_size(&self) -> [u32; 2] {
        self.window().inner_size().into()
    }
}
