# orr_io

File reads for orr: sector-aligned buffer arenas, unbuffered file handles that allow rename
while open, positioned reads, and batched completion rings on the Win32 I/O ring and io_uring.

orr's scenes use it to stream cooked archives into GPU memory. Use it directly for your own
streaming or tools.

orr_io is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. Its [API docs](https://orr.graphics/rust/orr_io/) are on orr.graphics.
