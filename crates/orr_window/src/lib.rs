//! Live OS display metadata for a window: whether HDR is enabled, luminance range
//! ([`DisplayHeadroom`] or nits), color primaries and refresh rate.
//!
//! Re-exported as `orr::output::window` (and `orr_output::window`). Pass the [`DisplayFeed`] to
//! `orr_output::Display` so tonemapping and swapchain encoding automatically adapt as a window
//! moves between monitors or toggles HDR.
//!
//! # Usage
//!
//! Call [`DisplayWatch::new`] with the window's [`RawWindowHandle`] on the thread that owns the
//! window. Keep the returned [`DisplayWatch`] alive for as long as you want updates, and share
//! its [`DisplayFeed`] across threads — [`DisplayFeed::latest`] returns the current
//! [`DisplayInfo`] alongside a monotonic change counter.
//!
//! # Platform support
//!
//! - Windows (Win32/DXGI): tracks HDR state, Windows HDR Calibration profiles / EDID luminance,
//!   primaries and refresh rate. Also exposes `hardware_scheduling` (whether hardware-accelerated
//!   GPU scheduling is active) and `set_message_hook` to intercept watched window messages.
//! - macOS (AppKit [`NSScreen`](https://developer.apple.com/documentation/appkit/nsscreen)):
//!   tracks EDR [`DisplayHeadroom`] and refresh rate.
//! - iOS (UIKit [`UIScreen`](https://developer.apple.com/documentation/uikit/uiscreen)): the same,
//!   for a window that is in a scene.
//! - Other platforms: [`DisplayWatch::new`] returns [`Error::UnsupportedWindow`]; construct a
//!   manual feed with [`DisplayFeed::hdr_off`] or [`DisplayFeed::new`] instead.

use std::fmt;
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use raw_window_handle::RawWindowHandle;

cfg_select! {
    windows => {
        mod win32;
        use win32 as imp;
        pub use win32::{hardware_scheduling, set_message_hook};
    }
    any(target_os = "macos", target_os = "ios") => {
        mod apple;
        use apple as imp;
    }
    _ => {
        mod none;
        use none as imp;
    }
}

/// A screen's extended dynamic range, as multiples of the OS's SDR white. That white moves with
/// the brightness setting and has no known luminance, so these don't convert to nits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DisplayHeadroom {
    /// What the screen can show now. It moves with brightness, and rises over some seconds
    /// once extended range content is showing.
    pub current: f32,
    /// The most the screen can reach.
    pub potential: f32,
    /// The most it shows without tone mapping of its own, on screens that report one.
    pub reference: Option<f32>,
}

/// What the OS reports for the window's monitor. With HDR on, the luminance fields are the
/// display's default HDR color profile (the Windows HDR Calibration app writes one), else
/// EDID; a consumer's request overrides them. An OS that only reports relative range fills
/// [`headroom`](Self::headroom) instead of the luminance fields.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DisplayInfo {
    /// Whether the OS has HDR on for the display.
    pub os_hdr_on: Option<bool>,
    /// Peak luminance in nits, for a small part of the screen.
    pub max_nits: Option<f32>,
    /// The luminance in nits the whole screen can hold at once.
    pub max_full_frame_nits: Option<f32>,
    /// Black's luminance in nits.
    pub min_nits: Option<f32>,
    /// The luminance in nits the OS shows SDR white at.
    pub sdr_white_nits: Option<f32>,
    /// The display's range relative to SDR white.
    pub headroom: Option<DisplayHeadroom>,
    /// The display's refresh rate.
    pub refresh_hz: Option<f32>,
    /// Red, green, blue and white, CIE 1931 xy. macOS and iOS give none.
    pub primaries_xy: Option<[[f32; 2]; 4]>,
}

/// A way to read the OS again, held by the watch that keeps the feed. Dropping the watch ends it.
type Refresh = Weak<dyn Fn() + Send + Sync>;

struct FeedState {
    latest: Mutex<(u64, DisplayInfo)>,
    refresh: OnceLock<Refresh>,
}

/// The latest [`DisplayInfo`] and a count that rises each time it changes. Clones share one
/// value; any thread may read or write it.
#[derive(Clone)]
pub struct DisplayFeed(Arc<FeedState>);

impl fmt::Debug for DisplayFeed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("DisplayFeed").field(&self.latest()).finish()
    }
}

impl DisplayFeed {
    /// A feed holding `info`, at change count 0.
    pub fn new(info: DisplayInfo) -> Self {
        Self(Arc::new(FeedState {
            latest: Mutex::new((0, info)),
            refresh: OnceLock::new(),
        }))
    }

    /// For a window whose OS report is unknown. Surfaces can list HDR encodings with HDR off
    /// (Windows lists PQ either way), and PQ on an SDR desktop looks dim and washed out, so
    /// it resolves to SDR.
    pub fn hdr_off() -> Self {
        Self::new(DisplayInfo {
            os_hdr_on: Some(false),
            ..DisplayInfo::default()
        })
    }

    /// Stores `info`, raising the count if it differs from the current value.
    pub fn set(&self, info: DisplayInfo) {
        let mut latest = self.0.latest.lock().unwrap_or_else(PoisonError::into_inner);
        if latest.1 != info {
            *latest = (latest.0 + 1, info);
        }
    }

    /// The change count and the current value.
    pub fn latest(&self) -> (u64, DisplayInfo) {
        *self.0.latest.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Asks for a new reading for the frame about to be drawn, from any thread and without
    /// waiting. Headroom on macOS and iOS moves between frames with no event for each step; off the main
    /// thread the reading lands a frame or so later. Nothing happens on other platforms, on a
    /// feed no watch keeps, or once its watch is gone.
    pub fn refresh(&self) {
        if let Some(read) = self.0.refresh.get().and_then(Weak::upgrade) {
            read();
        }
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn set_refresh(&self, read: Refresh) {
        let _ = self.0.refresh.set(read);
    }
}

/// Errors from orr_window.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// This platform has no watch for the window handle's kind of window.
    #[error("no display watch for this kind of window")]
    UnsupportedWindow,
    /// [`DisplayWatch::new`] ran on a thread other than the window's.
    #[error("a display watch must be made on the thread that owns the window")]
    NotWindowThread,
    /// A Windows call failed.
    #[cfg(windows)]
    #[error("display watch: {0}")]
    Windows(OsError),
}

/// An error the OS reported.
#[cfg(windows)]
#[derive(Debug, thiserror::Error)]
#[error(transparent)]
pub struct OsError(windows_core::Error);

/// A result with orr_window's [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Watches the monitor a window is on and publishes what the OS reports for it to a
/// [`DisplayFeed`]: on a timer, since some changes raise no event, and on the OS's events for
/// the window changing monitors and the display changing.
///
/// Create it on the thread that owns the window and pumps its events; reads happen there.
/// It may be dropped on any thread, and before or after the window is destroyed.
pub struct DisplayWatch {
    _imp: imp::Watch,
}

impl DisplayWatch {
    /// Watches `window` and returns the feed it keeps current, already holding a first
    /// reading.
    pub fn new(window: RawWindowHandle) -> Result<(Self, DisplayFeed)> {
        let (imp, feed) = imp::Watch::new(window)?;
        Ok((Self { _imp: imp }, feed))
    }
}

/// How far the SDR white, the peak and the headroom may move, as a share of their value, and
/// still count as unchanged: each change moves the tone curve, and the readings drift (macOS's
/// headroom follows the brightness setting).
const STEADY_TOLERANCE: f32 = 0.01;

/// `new` keeping the last SDR white, peak and current headroom while each stays within
/// `STEADY_TOLERANCE` of `new`'s.
#[cfg_attr(
    not(any(windows, target_os = "macos", target_os = "ios", test)),
    expect(dead_code, reason = "used by the platform watches")
)]
fn steady(last: DisplayInfo, mut new: DisplayInfo) -> DisplayInfo {
    let hold = |old: Option<f32>, new: Option<&mut f32>| {
        if let (Some(old), Some(value)) = (old, new)
            && (*value - old).abs() <= STEADY_TOLERANCE * old
        {
            *value = old;
        }
    };
    hold(last.sdr_white_nits, new.sdr_white_nits.as_mut());
    hold(last.max_nits, new.max_nits.as_mut());
    hold(
        last.headroom.map(|h| h.current),
        new.headroom.as_mut().map(|h| &mut h.current),
    );
    new
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdr_white_and_peak_stay_through_small_changes_only() {
        let with = |nits: f32| DisplayInfo {
            os_hdr_on: Some(true),
            sdr_white_nits: Some(nits),
            max_nits: Some(nits * 4.0),
            ..DisplayInfo::default()
        };
        assert_eq!(steady(with(200.0), with(201.0)), with(200.0));
        assert_eq!(steady(with(200.0), with(203.0)), with(203.0));
        assert_eq!(
            steady(DisplayInfo::default(), with(200.0)),
            with(200.0),
            "a first reading stands"
        );
    }

    #[test]
    fn current_headroom_stays_through_small_changes_only() {
        let with = |current: f32| DisplayInfo {
            headroom: Some(DisplayHeadroom {
                current,
                potential: 8.0,
                reference: None,
            }),
            ..DisplayInfo::default()
        };
        assert_eq!(steady(with(2.0), with(2.01)), with(2.0));
        assert_eq!(steady(with(2.0), with(2.03)), with(2.03));
    }
}
