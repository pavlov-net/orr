# orr_gpu

orr's GPU interface, after the No Graphics API model: one device with GPU memory reached by
address, a texture heap, compute, vertex, mesh and ray tracing pipelines whose only parameter
is a root, stage barriers and timeline submits. Vulkan is the backend everywhere but Apple
targets, which use Metal 4 through the same API.

Applications using `orr` reach it as `orr::gpu`.

orr_gpu is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. Its [API docs](https://orr.graphics/rust/orr_gpu/) are on orr.graphics.
