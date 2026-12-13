# orr_cook

Asset cook for orr: imports glTF 2.0, OpenUSD, MaterialX, OpenVDB and image sources into
GPU-ready `.orr` archives, which the renderer mounts and streams.

Run the `orr_cook` binary on a TOML manifest, or call `cook` from Rust to cook ahead of time or
in-process.

orr_cook is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. Its [API docs](https://orr.graphics/rust/orr_cook/) are on orr.graphics.
