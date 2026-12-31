//! A device with NVIDIA's NGX.

use std::sync::MutexGuard;

use orr_gpu::Device;
use orr_output::dlss::{DlssSdk, Uuid};

pub const PROJECT_ID: Uuid = Uuid::from_u128(0x6a3c1e0d_9b2f_4c7a_8e15_3d0f7b9a2c41);

/// A device with NGX, for one test at a time: NGX's state and the driver's latency reports are the
/// process's.
pub fn dlss() -> (MutexGuard<'static, ()>, Device, DlssSdk) {
    let turn = crate::gpu::serial();
    let hooks = DlssSdk::device_hooks(PROJECT_ID);
    let device = crate::gpu::device_with_hooks(&[&hooks]).unwrap();
    let sdk = DlssSdk::new(&device, PROJECT_ID).expect("NGX init");
    (turn, device, sdk)
}

/// Whether NGX generates frames on `sdk`'s device, with a warning when it does not.
pub fn generates_frames(sdk: &DlssSdk) -> bool {
    let fg = sdk.support().fg;
    if !fg {
        log::warn!("skipped: NGX offers no frame generation here");
    }
    fg
}
