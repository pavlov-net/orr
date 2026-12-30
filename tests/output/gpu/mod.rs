//! orr_output's passes on the GPU against the Slang CPU target and CPU models, with validation
//! on. Tests that need a process of their own are targets in `tests/output`.

mod accumulate;
mod camera_effects;
mod exposure;
mod gpui;
mod hooks;
mod offscreen;
#[cfg(all(feature = "oidn", not(target_vendor = "apple")))]
mod oidn;
mod screenshot;
mod tonemap;
mod ui;
mod ui_only;
mod white_balance;
