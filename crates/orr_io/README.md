# orr_io

Fast file reads for orr, used to stream assets from disk to the GPU. It queues many reads at once
with Windows' I/O rings or Linux's io_uring, and uses plain reads elsewhere.

orr uses it internally. Use it directly only for your own streaming or tools.

orr_io is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. See its [API docs](https://orr.graphics/rust/orr_io/).
