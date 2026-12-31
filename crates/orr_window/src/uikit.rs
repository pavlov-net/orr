//! The `UIScreen` a UIKit view is on.

use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_foundation::NSNotificationName;
pub(super) use objc2_ui_kit::UIView as View;
use objc2_ui_kit::{
    UIApplicationDidBecomeActiveNotification, UIScreenBrightnessDidChangeNotification,
    UIScreenModeDidChangeNotification, UIScreenReferenceDisplayModeStatusDidChangeNotification,
};
use raw_window_handle::RawWindowHandle;

use crate::{DisplayHeadroom, DisplayInfo};

/// The view `window` names.
pub(super) fn view(window: RawWindowHandle) -> Option<NonNull<View>> {
    match window {
        RawWindowHandle::UiKit(handle) => Some(handle.ui_view.cast()),
        _ => None,
    }
}

/// What to read again on, with the object that posts it: the app coming to the front, and changes
/// to a screen's brightness, mode and reference mode.
pub(super) fn events(_: &View) -> [(&'static NSNotificationName, Option<Retained<AnyObject>>); 4] {
    // SAFETY: UIKit's notification names are constants, set before any code runs.
    unsafe {
        [
            (UIApplicationDidBecomeActiveNotification, None),
            (UIScreenBrightnessDidChangeNotification, None),
            (UIScreenModeDidChangeNotification, None),
            (
                UIScreenReferenceDisplayModeStatusDidChangeNotification,
                None,
            ),
        ]
    }
}

/// What the view's screen reports; none while its window is in no scene. HDR is on when the
/// potential headroom is above 1.
pub(super) fn read(view: &View) -> Option<DisplayInfo> {
    let screen = view.window()?.windowScene()?.screen();
    // Anything but a number is no headroom: an infinity would reach the tone curve as its peak.
    let finite = |v: f64| Some(v as f32).filter(|v| v.is_finite());
    let potential = finite(screen.potentialEDRHeadroom()).unwrap_or(1.0);
    let current = finite(screen.currentEDRHeadroom()).unwrap_or(1.0);
    let fps = screen.maximumFramesPerSecond();
    Some(DisplayInfo {
        os_hdr_on: Some(potential > 1.0),
        headroom: Some(DisplayHeadroom {
            current,
            potential,
            reference: None,
        }),
        refresh_hz: (fps > 0).then_some(fps as f32),
        ..DisplayInfo::default()
    })
}
