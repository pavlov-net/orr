# orr_oidn

The temporal denoiser and upscaler of Intel's Open Image Denoise 3 for orr, on any Vulkan GPU orr
runs on. The crate is empty on Apple devices.

The network runs in orr's own kernels. Its trained weights aren't part of the crate: give it the
file from [its weights repository](https://github.com/RenderKit/oidn-weights/tree/oidn3) or one of a
smaller network pruned from it.

Applications using `orr` get it as `orr::output::oidn`, through `orr`'s default `oidn` feature.

orr_oidn is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. See its [API docs](https://orr.graphics/rust/orr_oidn/).
