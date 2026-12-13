# orr_lighting

Light transport for orr: the path tracer that lights each view, with the real-time OpenPBR
BSDF, light selection over presampled tiles, the baked environment and its importance sampling,
the world cache, caustics, subsurface scattering and media.

Applications using `orr` reach it as `orr::lighting`.

orr_lighting is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. Its [API docs](https://orr.graphics/rust/orr_lighting/) are on orr.graphics.
