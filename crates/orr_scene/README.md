# orr_scene

Scenes for orr: global asset state and resident scenes, their GPU tables, the per-frame upload
windows, views and the frame skeleton. It draws each view's geometry into a G-buffer, which
orr_lighting and orr_output then light and display.

Applications using `orr` reach it as `orr::scene`.

orr_scene is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. Its [API docs](https://orr.graphics/rust/orr_scene/) are on orr.graphics.
