# orr_window

What a window's OS reports for orr: whether HDR is on, the display's luminance range, color
primaries and refresh rate, on Windows and macOS.

Applications using `orr` reach it as `orr::output::window`. orr's display output reads it to
adapt as a window moves between monitors or HDR turns on or off.

orr_window is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. Its [API docs](https://orr.graphics/rust/orr_window/) are on orr.graphics.
