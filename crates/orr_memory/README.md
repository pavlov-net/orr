# orr_memory

GPU memory allocators for orr: Vulkan Memory Allocator pools, Metal placement heap pools,
transient arenas and an offset allocator.

Applications normally allocate through `orr_gpu`'s device. Use this crate directly for custom
sub-allocators or GPU backends.

orr_memory is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. Its [API docs](https://orr.graphics/rust/orr_memory/) are on orr.graphics.
