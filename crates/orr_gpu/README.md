# orr_gpu

orr's thin layer over the GPU. Shaders reach memory through plain GPU addresses instead of
descriptor sets or buffer objects, following Sebastian Aaltonen's No Graphics API design. It runs on
Vulkan, and on Metal 4 on Apple devices, with the same API on both.

Applications using `orr` get it as `orr::gpu`.

orr_gpu is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. See its [API docs](https://orr.graphics/rust/orr_gpu/).
