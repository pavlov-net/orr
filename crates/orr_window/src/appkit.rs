//! The `NSScreen` an AppKit view is on.

use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::AnyObject;
pub(super) use objc2_app_kit::NSView as View;
use objc2_app_kit::{
    NSApplicationDidChangeScreenParametersNotification, NSWindowDidBecomeKeyNotification,
    NSWindowDidChangeBackingPropertiesNotification, NSWindowDidChangeScreenNotification,
};
use objc2_foundation::NSNotificationName;
use raw_window_handle::RawWindowHandle;

use crate::{DisplayHeadroom, DisplayInfo};

/// The view `window` names.
pub(super) fn view(window: RawWindowHandle) -> Option<NonNull<View>> {
    match window {
        RawWindowHandle::AppKit(handle) => Some(handle.ns_view.cast()),
        _ => None,
    }
}

/// What to read again on, with the object that posts it: moves to another screen, backing scale
/// changes, gaining focus and changes to the screen configuration.
pub(super) fn events(
    view: &View,
) -> [(&'static NSNotificationName, Option<Retained<AnyObject>>); 4] {
    let window = view.window().map(Into::into);
    // SAFETY: AppKit's notification names are constants, set before any code runs.
    unsafe {
        [
            (NSWindowDidChangeScreenNotification, window.clone()),
            (
                NSWindowDidChangeBackingPropertiesNotification,
                window.clone(),
            ),
            (NSWindowDidBecomeKeyNotification, window),
            (NSApplicationDidChangeScreenParametersNotification, None),
        ]
    }
}

/// What the view's screen reports; none without one. HDR is on when the potential headroom is above
/// 1: built-in XDR screens always, external HDR screens with their High Dynamic Range setting on.
pub(super) fn read(view: &View) -> Option<DisplayInfo> {
    let screen = view.window()?.screen()?;
    // Anything but a number is no headroom: an infinity would reach the tone curve as its peak.
    let finite = |v: f64| Some(v as f32).filter(|v| v.is_finite());
    let potential =
        finite(screen.maximumPotentialExtendedDynamicRangeColorComponentValue()).unwrap_or(1.0);
    let current = finite(screen.maximumExtendedDynamicRangeColorComponentValue()).unwrap_or(1.0);
    let reference = finite(screen.maximumReferenceExtendedDynamicRangeColorComponentValue());
    let fps = screen.maximumFramesPerSecond();
    Some(DisplayInfo {
        os_hdr_on: Some(potential > 1.0),
        headroom: Some(DisplayHeadroom {
            current,
            potential,
            // 0 on screens without one.
            reference: reference.filter(|r| *r > 0.0),
        }),
        refresh_hz: (fps > 0).then_some(fps as f32),
        ..DisplayInfo::default()
    })
}
