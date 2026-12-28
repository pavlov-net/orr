//! A window for swapchain tests. Each platform's has the same calls.

#[cfg(target_os = "macos")]
mod appkit;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(windows)]
mod win32;

#[cfg(target_os = "macos")]
pub use appkit::Window;
#[cfg(target_os = "linux")]
pub use linux::Window;
#[cfg(windows)]
pub use win32::Window;

/// Whether windows can open here: a Linux machine can lack a display.
pub fn available() -> bool {
    !cfg!(target_os = "linux")
        || ["WAYLAND_DISPLAY", "DISPLAY"]
            .iter()
            .any(|var| std::env::var_os(var).is_some_and(|v| !v.is_empty()))
}
