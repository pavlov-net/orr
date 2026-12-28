//! A window's `VkSurfaceKHR`, on each window system orr presents to.

use std::ffi::CStr;

use lye::khr::{wayland_surface, win32_surface, xcb_surface, xlib_surface};
use lye::vk;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

use super::device::Shared;
use super::features;
use crate::Error;

/// The instance extension of each window system, enabled where the instance offers it: a Linux
/// machine can have one, both or neither of X11 and Wayland.
pub(super) const EXTENSIONS: [&CStr; 4] = [
    win32_surface::NAME,
    xlib_surface::NAME,
    xcb_surface::NAME,
    wayland_surface::NAME,
];

/// The surface of `window`, on an instance with the extensions `enabled`.
///
/// # Safety
///
/// The handles name a live window and its live display connection, and both outlive the surface.
pub(super) unsafe fn create(
    shared: &Shared,
    enabled: &[&CStr],
    window: RawWindowHandle,
    display: RawDisplayHandle,
) -> Result<vk::SurfaceKHR, Error> {
    let (entry, instance) = (&shared.entry, &shared.instance);
    let invalid = |what: &str| Error::Invalid(what.into());
    let need = |name: &CStr| {
        let missing = || features::unsupported("instance", name.to_string_lossy().into_owned());
        enabled.contains(&name).ok_or_else(missing)
    };
    match (window, display) {
        (RawWindowHandle::Win32(w), _) => {
            need(win32_surface::NAME)?;
            let hinstance = w
                .hinstance
                .ok_or_else(|| invalid("the Win32 window handle has no HINSTANCE"))?;
            let info = vk::Win32SurfaceCreateInfoKHR::default()
                .hwnd(w.hwnd.get())
                .hinstance(hinstance.get());
            let fns = win32_surface::Instance::load(entry, instance);
            // SAFETY: forwarded from the caller.
            unsafe { fns.create_win32_surface(&info, None) }
                .map_err(Error::vk("vkCreateWin32SurfaceKHR"))
        }
        (RawWindowHandle::Xlib(w), RawDisplayHandle::Xlib(d)) => {
            need(xlib_surface::NAME)?;
            let connection = d
                .display
                .ok_or_else(|| invalid("the Xlib display handle has no Display"))?;
            let info = vk::XlibSurfaceCreateInfoKHR::default()
                .dpy(connection.as_ptr().cast())
                .window(w.window);
            let fns = xlib_surface::Instance::load(entry, instance);
            // SAFETY: forwarded from the caller.
            unsafe { fns.create_xlib_surface(&info, None) }
                .map_err(Error::vk("vkCreateXlibSurfaceKHR"))
        }
        (RawWindowHandle::Xcb(w), RawDisplayHandle::Xcb(d)) => {
            need(xcb_surface::NAME)?;
            let connection = d
                .connection
                .ok_or_else(|| invalid("the XCB display handle has no connection"))?;
            let info = vk::XcbSurfaceCreateInfoKHR::default()
                .connection(connection.as_ptr().cast())
                .window(w.window.get());
            let fns = xcb_surface::Instance::load(entry, instance);
            // SAFETY: forwarded from the caller.
            unsafe { fns.create_xcb_surface(&info, None) }
                .map_err(Error::vk("vkCreateXcbSurfaceKHR"))
        }
        (RawWindowHandle::Wayland(w), RawDisplayHandle::Wayland(d)) => {
            need(wayland_surface::NAME)?;
            let info = vk::WaylandSurfaceCreateInfoKHR::default()
                .display(d.display.as_ptr().cast())
                .surface(w.surface.as_ptr().cast());
            let fns = wayland_surface::Instance::load(entry, instance);
            // SAFETY: forwarded from the caller.
            unsafe { fns.create_wayland_surface(&info, None) }
                .map_err(Error::vk("vkCreateWaylandSurfaceKHR"))
        }
        (window, display) => Err(Error::Invalid(format!(
            "no Vulkan surface for the window {window:?} on the display {display:?}"
        ))),
    }
}
