# orr_memory

GPU memory allocation for orr, built on Vulkan Memory Allocator and Metal heaps.

Applications allocate through `orr_gpu` instead. Use this crate directly only to build your own
allocators.

orr_memory is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. See its [API docs](https://orr.graphics/rust/orr_memory/).
