//! What the phone reports of itself: memory left, heat, and where the app's files are.

use std::path::PathBuf;

/// The folder of the files the app ships with: its bundle, which on iOS holds the executable too.
pub(crate) fn resources() -> PathBuf {
    let exe = std::env::current_exe().expect("executable path");
    exe.parent().expect("the executable's folder").to_owned()
}

/// `name` in the app's own folder, such as `Documents`, made if missing.
pub(crate) fn home(name: &str) -> PathBuf {
    let dir = PathBuf::from(std::env::var_os("HOME").expect("HOME")).join(name);
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    dir
}

/// MiB of memory the process holds as the OS counts it against its limit, and MiB it may still
/// take, of `limit` where the OS sets none; none where neither says.
pub(crate) fn memory(limit: Option<u64>) -> [Option<u64>; 2] {
    let [used, left] = cfg_select! {
        target_vendor = "apple" => [footprint(), left()],
        _ => [None; 2],
    };
    let of_limit = || Some(limit?.saturating_sub(used?));
    [used, left.or_else(of_limit)]
}

/// `phys_footprint` of the kernel's `task_vm_info`.
#[cfg(target_vendor = "apple")]
fn footprint() -> Option<u64> {
    /// The flavor of `task_info` that fills a `task_vm_info`.
    const TASK_VM_INFO: libc::task_flavor_t = 22;
    /// The struct's first revision, whose fields come to 19 words, `phys_footprint` last.
    const WORDS: usize = 19;
    let mut info = [0_u64; WORDS];
    let mut count = (size_of_val(&info) / size_of::<libc::integer_t>()) as u32;
    // SAFETY: the kernel writes at most `count` integers to `info`, which has room for them.
    let status = unsafe {
        #[expect(
            deprecated,
            reason = "libc has no other way to name the process's own task"
        )]
        let task = libc::mach_task_self();
        libc::task_info(task, TASK_VM_INFO, info.as_mut_ptr().cast(), &raw mut count)
    };
    (status == libc::KERN_SUCCESS).then_some(info[WORDS - 1] >> 20)
}

#[cfg(all(target_vendor = "apple", target_os = "ios"))]
fn left() -> Option<u64> {
    unsafe extern "C" {
        safe fn os_proc_available_memory() -> usize;
    }
    Some(os_proc_available_memory() as u64 >> 20)
}

#[cfg(all(target_vendor = "apple", not(target_os = "ios")))]
fn left() -> Option<u64> {
    None
}

/// How hot the phone says it is, from nominal through fair and serious to critical.
pub(crate) fn heat() -> &'static str {
    cfg_select! {
        target_os = "ios" => {
            use objc2_foundation::{NSProcessInfo, NSProcessInfoThermalState as Heat};
            match NSProcessInfo::processInfo().thermalState() {
                Heat::Nominal => "nominal",
                Heat::Fair => "fair",
                Heat::Serious => "serious",
                Heat::Critical => "critical",
                _ => "unknown",
            }
        }
        _ => "unknown",
    }
}

/// Puts `window` on the screen and keeps the screen on. Call it on the main thread.
///
/// iOS shows only windows that belong to a scene of the app, and winit gives its windows none.
#[cfg(target_os = "ios")]
pub(crate) fn show(window: &winit::window::Window) {
    use objc2::runtime::AnyObject;
    use objc2::{class, msg_send};
    use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};

    let handle = window.window_handle().expect("window handle").as_raw();
    let RawWindowHandle::UiKit(handle) = handle else {
        panic!("{handle:?} is no UIKit view");
    };
    let view: *mut AnyObject = handle.ui_view.as_ptr().cast();
    // SAFETY: the view is `window`'s, UIKit is up while winit runs the app's events, on the main
    // thread, and each message has the types UIKit declares. The app has one scene, a window scene
    // by its Info.plist.
    unsafe {
        let app: *mut AnyObject = msg_send![class!(UIApplication), sharedApplication];
        let () = msg_send![app, setIdleTimerDisabled: true];
        let scenes: *mut AnyObject = msg_send![app, connectedScenes];
        let scene: *mut AnyObject = msg_send![scenes, anyObject];
        assert!(!scene.is_null(), "the app has no scene");
        let window: *mut AnyObject = msg_send![view, window];
        let () = msg_send![window, setWindowScene: scene];
        let () = msg_send![window, makeKeyAndVisible];
    }
}
