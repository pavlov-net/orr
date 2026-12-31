# orr_window

Tells orr what the screen under a window can show: whether HDR is on, how bright it gets, its colors
and its refresh rate. Works on Windows, macOS and iOS.

Applications using `orr` get it as `orr::output::window`. orr uses it to keep the picture right as a
window moves between screens or HDR is turned on or off.

orr_window is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. See its [API docs](https://orr.graphics/rust/orr_window/).
