# orr_atmosphere

Renders a physically based sky and atmosphere for orr, with optional ground fog. It works out how
sunlight scatters through air, dust and ozone over a round planet, one wavelength at a time.

To use it, add it to orr's shaders from your `build.rs` with `orr_shaders`.

orr_atmosphere is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan
and Metal. See its [API docs](https://orr.graphics/rust/orr_atmosphere/).
