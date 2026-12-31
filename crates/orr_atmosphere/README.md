# orr_atmosphere

Renders a physically based sky and atmosphere for orr, with optional ground fog and clouds. It works out how
sunlight scatters through air, dust and ozone over a round planet, one wavelength at a time.
Clouds move with the wind, cast shadows on the ground and the air, and follow the flow over
mountains. See the `clouds` example for views from below the cloud base to orbit.

To use it, add it to orr's shaders from your `build.rs` with `orr_shaders`.

orr_atmosphere is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan
and Metal. See its [API docs](https://orr.graphics/rust/orr_atmosphere/).
