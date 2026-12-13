# orr_output

Display output for orr: everything between a view's lit radiance and the window. That covers
ray reconstruction, exposure, depth of field, motion blur, glare, GT7 tone mapping, HDR display
encoding, the UI layer and presentation.

Applications using `orr` reach it as `orr::output`.

orr_output is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. Its [API docs](https://orr.graphics/rust/orr_output/) are on orr.graphics.
