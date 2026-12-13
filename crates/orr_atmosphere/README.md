# orr_atmosphere

Planetary sky and atmosphere for orr: spectral Rayleigh, aerosol and ozone scattering over a
planet, with an optional height fog layer. It builds on Eric Bruneton's precomputed atmospheric
scattering and Sébastien Hillaire's sky-view LUT.

To use it, link its sky and air into orr's shaders from your `build.rs` with `orr_shaders`.

orr_atmosphere is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan
and Metal. See its [API docs](https://orr.graphics/rust/orr_atmosphere/).
